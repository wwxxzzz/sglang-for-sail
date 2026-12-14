"""CPU-only unit tests for the Kimi-K3.1-Pro ZW-M890P performance & compatibility patches.

Covers every unmerged patch packaged in ``perf/kimi-k31-pro-m890p``:
1. SAIL platform hook (nested ``text_config.qk_rope_head_dim`` + DFLASH FP8 KV
   exemption) and ``DFlashWorkerV2`` PP0 ``_info_dumper`` guards.
2. Online channel-wise FP8 W8A8 helpers and reload/update guards
   (``SGLANG_SAIL_KIMI_DENSE_W8A8``).
3. Kimi-K3 redundant expert / EPLB parameter exposure
   (``get_moe_weights`` / ``routed_experts_weights_of_layer``).
4. PP2 disaggregated prefill early KV send + grammar advancement
   (``SGLANG_PP2_EARLY_SEND_KV`` / ``SGLANG_PP2_EARLY_SEND_GRAMMAR``).
5. PP0 early HTTP 200 handoff response (``SGLANG_PP0_EARLY_HTTP_RESPONSE``).
6. Event-guarded HiCache host-prefix early RDMA send
   (``SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX``).
7. DSA TopK V2 zero-copy ragged helper for compressed FP4 indexer logits.
"""

from __future__ import annotations

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import platform_hook
from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.quantization import online_channelwise_fp8 as w8a8
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3LinearForCausalLM,
    KimiK3MoE,
)
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.utils import LazyValue
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeTimeStats:
    def __init__(self):
        self.prefill_finished = 0
        self.transfer_queue_entry = 0
        self.completion = 0
        self.trace_ctx = SimpleNamespace(abort=lambda **kwargs: None)

    def set_prefill_finished_time(self):
        self.prefill_finished += 1

    def set_prefill_transfer_queue_entry_time(self):
        self.transfer_queue_entry += 1

    def set_completion_time(self):
        self.completion += 1


class _FakeReq(FakeReq):
    def __init__(self, rid: str = "req-1", **overrides):
        super().__init__()
        self.rid = rid
        self.pending_bootstrap = False
        self.bootstrap_host = "10.0.0.1"
        self.beam_group = None
        self.to_abort = False
        self.to_finish = None
        self.finished_reason = None
        self.discard_output_reason = None
        self.grammar = None
        self.return_logprob = False
        self.return_routed_experts = False
        self.return_hidden_states = False
        self.return_indexer_topk = False
        self.return_sampling_mask = False
        self.finished_output = None
        self.output_ids = []
        self.hidden_states_tensor = None
        self.output_dsa_topk_indices = None
        self.disagg_kv_sender = SimpleNamespace(
            _early_send_wait_event=None,
            mark_prefill_complete=Mock(),
        )
        self.metadata_buffer_index = 0
        self.time_stats = _FakeTimeStats()
        self.prefix_len = 256
        self.host_hit_length = 128
        self.early_send_prefix_end = None
        self.start_send_idx = 0
        self.kv = SimpleNamespace(cache_protected_len=256)
        self.queue_membership = None
        for k, v in overrides.items():
            setattr(self, k, v)

    def finished(self) -> bool:
        return self.finished_reason is not None

    def finish_outside_step(self, reason) -> None:
        self.finished_reason = reason

    def request_finish(self, reason) -> None:
        self.finished_reason = reason


class TestEnvFlagDefaults(unittest.TestCase):
    def test_all_new_perf_flags_default_false(self):
        for flag in (
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8,
            envs.SGLANG_PP2_EARLY_SEND_KV,
            envs.SGLANG_PP2_EARLY_SEND_GRAMMAR,
            envs.SGLANG_PP0_EARLY_HTTP_RESPONSE,
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX,
        ):
            self.assertFalse(flag.get(), f"{flag.name} must default to False")
            with flag.override(True):
                self.assertTrue(flag.get())
            self.assertFalse(flag.get())


class TestPlatformHookAndDFlashPP0(unittest.TestCase):
    def _make_view(self, hf_config, **overrides):
        fields = dict(
            attention_backend="dsa",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            dsa_prefill_backend="flashmla_sparse_q8",
            dsa_decode_backend="flashmla_kv",
            kv_cache_dtype="fp8_e4m3",
            enable_mixed_chunk=False,
            enable_hisparse=False,
            enable_pdmux=False,
            speculative_draft_attention_backend="flashmla",
            speculative_algorithm="DFLASH",
        )
        fields.update(overrides)
        record = SimpleNamespace(**fields)
        record._model_config = SimpleNamespace(hf_config=hf_config)
        return ResolvedView(record)

    def test_multimodal_text_config_and_dflash_keep_fp8_kv(self):
        mm_cfg = SimpleNamespace(text_config=SimpleNamespace(qk_rope_head_dim=64))
        flat_none_text_cfg = SimpleNamespace(text_config=None, qk_rope_head_dim=64)
        bad_rope_cfg = SimpleNamespace(
            text_config=SimpleNamespace(qk_rope_head_dim=128)
        )
        plat = SimpleNamespace(is_sail=True, device_sm=89)

        with patch.object(platform_hook, "get_platform", return_value=plat):
            # Multimodal text_config + DFLASH keeps fp8_e4m3
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(mm_cfg)
                ),
                {},
            )
            # Case-insensitive DFLASH match
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(mm_cfg, speculative_algorithm="dflash")
                ),
                {},
            )
            # text_config=None safely falls back to flat hf_config
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(flat_none_text_cfg)
                ),
                {},
            )
            # Both phases flashmla_kv + DFLASH flashmla keeps fp8_e4m3
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(
                        mm_cfg,
                        dsa_prefill_backend="flashmla_kv",
                        dsa_decode_backend="flashmla_kv",
                    )
                ),
                {},
            )
            # Non-64 rope width still falls back to auto
            self.assertEqual(
                platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                    self._make_view(bad_rope_cfg)
                ),
                {"kv_cache_dtype": "auto"},
            )
            # EAGLE / unset speculative_algorithm with flashmla draft still falls back
            for algo in (None, "EAGLE", "NEXTN"):
                self.assertEqual(
                    platform_hook._sail_flashmla_fp8_kv_cache_fallback(
                        self._make_view(mm_cfg, speculative_algorithm=algo)
                    ),
                    {"kv_cache_dtype": "auto"},
                )

    def test_dflash_worker_pp0_missing_info_dumper_guard(self):
        # Uninitialized worker without _info_dumper and without _target_worker:
        # must NOT recurse or delegate through __getattr__.
        worker = object.__new__(DFlashWorkerV2)
        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()  # must not raise

        # Explicit None (PP0 early-return state)
        worker._info_dumper = None
        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()

        # Present dumper delegates normally
        fake_dumper = Mock()
        fake_dumper.dump.return_value = {"steps": 3}
        worker._info_dumper = fake_dumper
        out = worker.dump_info_records()
        self.assertEqual(out["steps"], 3)
        self.assertIn("simulate_acc_len", out)
        worker.clear_info_records()
        fake_dumper.clear.assert_called_once()


class TestOnlineChannelwiseFp8W8A8(unittest.TestCase):
    @staticmethod
    def _fake_per_token_quant_fp8(x: torch.Tensor, output_q=None, output_s=None):
        max_abs = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = max_abs / 448.0
        q = (x.float() / scale).to(torch.float8_e4m3fn)
        if output_q is not None:
            output_q.copy_(q)
            q = output_q
        if output_s is not None:
            output_s.copy_(scale)
            scale = output_s
        return q, scale

    def test_enablement_and_loader_guards(self):
        sail = SimpleNamespace(is_sail=True)
        non_sail = SimpleNamespace(is_sail=False)
        with patch.object(w8a8, "get_platform", return_value=sail):
            self.assertFalse(w8a8.sail_is_kimi_w8a8_enabled())
            # No-op when flag is False
            w8a8.sail_reject_kimi_w8a8_loader(SimpleNamespace(), "sharded_state")
            with envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True):
                self.assertTrue(w8a8.sail_is_kimi_w8a8_enabled())
                with patch(
                    "sglang.srt.configs.model_config.is_kimi_k3", return_value=True
                ):
                    with self.assertRaisesRegex(ValueError, "sharded_state"):
                        w8a8.sail_reject_kimi_w8a8_loader(
                            SimpleNamespace(hf_config=SimpleNamespace()),
                            "sharded_state",
                        )
        with patch.object(w8a8, "get_platform", return_value=non_sail):
            with envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True):
                self.assertFalse(w8a8.sail_is_kimi_w8a8_enabled())

    def test_quantize_apply_and_host_staged_reload(self):
        method = w8a8.OnlineChannelwiseFp8LinearMethod()
        layer = torch.nn.Linear(16, 64, bias=False, dtype=torch.bfloat16)
        layer.quant_method = method

        with patch.object(
            w8a8,
            "sglang_per_token_quant_fp8",
            side_effect=self._fake_per_token_quant_fp8,
        ):
            method.process_weights_after_loading(layer)
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(layer.channel_scale.shape), (64, 1))

            # apply_into rejects non-bf16 input / output and handles 0-element tensor
            with self.assertRaises(ValueError):
                method.apply(layer, torch.zeros((2, 16), dtype=torch.float32))
            empty_out = torch.empty((0, 64), dtype=torch.bfloat16)
            self.assertIs(
                method.apply_into(
                    layer, torch.empty((0, 16), dtype=torch.bfloat16), empty_out
                ),
                empty_out,
            )

            def _fake_gemm(q, qs, w, ws, out):
                out.copy_(((q.float() * qs) @ (w.float() * ws).T).to(torch.bfloat16))

            x = torch.randn((3, 16), dtype=torch.bfloat16)
            with patch.object(w8a8, "gemm_nt_f8f8bf16", side_effect=_fake_gemm):
                out = method.apply(layer, x)
            self.assertEqual(out.shape, (3, 64))
            self.assertEqual(out.dtype, torch.bfloat16)

            # Host-staged reload rolls back cleanly on exception
            orig_fp8 = layer.weight.detach()
            orig_ptr = orig_fp8.data_ptr()
            with self.assertRaises(RuntimeError):
                with w8a8.host_staged_reload_context(layer, torch.device("cpu")):
                    self.assertTrue(method.is_reload_staged_on_host(layer))
                    self.assertEqual(layer.weight.dtype, torch.bfloat16)
                    raise RuntimeError("simulated disk read error")
            self.assertFalse(method.is_reload_staged_on_host(layer))
            self.assertEqual(layer.weight.data_ptr(), orig_ptr)
            self.assertTrue(
                torch.equal(layer.weight.data.view(torch.uint8), orig_fp8.view(torch.uint8))
            )

            # Successful host-staged reload requantizes back into packed buffer
            with w8a8.host_staged_reload_context(layer, torch.device("cpu")):
                layer.weight.data.fill_(1.0)
                self.assertTrue(
                    method.postprocess_on_host_if_staged(layer, torch.device("cpu"))
                )
            self.assertFalse(method.is_reload_staged_on_host(layer))
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)

    def test_in_memory_weight_update_error_allows_disk_reload(self):
        model = torch.nn.Module()
        model._in_memory_weight_update_error = w8a8.SAIL_KIMI_W8A8_IN_MEMORY_UPDATE_ERROR
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            self.assertEqual(
                _unsupported_derived_weight_cache_error(model, from_disk=False),
                w8a8.SAIL_KIMI_W8A8_IN_MEMORY_UPDATE_ERROR,
            )
            self.assertIsNone(
                _unsupported_derived_weight_cache_error(model, from_disk=True)
            )


class TestKimiK3RedundantExpertsAndEplb(unittest.TestCase):
    def test_routed_experts_weights_of_layer_and_forwarding(self):
        moe = object.__new__(KimiK3MoE)
        w13 = torch.nn.Parameter(torch.randn(114, 8, 4))
        w2 = torch.nn.Parameter(torch.randn(114, 4, 8))
        bias = torch.nn.Parameter(torch.zeros(114))
        global_p = torch.nn.Parameter(torch.ones(114))
        global_p._sglang_require_global_experts = True
        moe.experts = SimpleNamespace(
            num_local_experts=114,
            named_parameters=lambda: [
                ("w13_weight", w13),
                ("w2_weight", w2),
                ("correction_bias", bias),
                ("global_p", global_p),
            ],
        )

        dense_layer = SimpleNamespace(mlp=torch.nn.Identity())
        moe_layer = SimpleNamespace(mlp=moe)
        lm = object.__new__(KimiK3LinearForCausalLM)
        lm.model = SimpleNamespace(
            start_layer=0,
            end_layer=2,
            layers=[dense_layer, moe_layer],
        )
        lm._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: lm.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(lm.model.start_layer, lm.model.end_layer)
                if isinstance(lm.model.layers[layer_id].mlp, KimiK3MoE)
            }
        )
        vlm = object.__new__(KimiK3ForConditionalGeneration)
        torch.nn.Module.__init__(vlm)
        vlm.language_model = lm

        mapping = vlm.routed_experts_weights_of_layer
        self.assertEqual(list(mapping.keys()), [1])
        self.assertEqual(len(mapping[1]), 2)
        self.assertTrue(torch.equal(mapping[1][0], w13.data))
        self.assertTrue(torch.equal(mapping[1][1], w2.data))


class _PPDisaggScheduler(SchedulerPPMixin, SchedulerDisaggregationPrefillMixin):
    def __init__(self, *, is_first_rank: bool, is_last_rank: bool, pp_size: int = 2):
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.pp_group = SimpleNamespace(
            is_first_rank=is_first_rank,
            is_last_rank=is_last_rank,
        )
        self.pp_loop_size = pp_size + 1
        self.mbs = [None] * self.pp_loop_size
        self.mb_metadata = [None] * self.pp_loop_size
        self._pp1_early_send_pending = None
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.send_kv_chunk = Mock()
        self.checkpoint_disagg_prefill = Mock()
        self.output_streamer = SimpleNamespace(stream_output=Mock())
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=lambda b, r: None,
            move_logprobs_to_cpu=lambda **kwargs: None,
            _maybe_collect_customized_info=lambda i, req, lo: None,
        )
        self._retire_aborted_prefill_result = Mock(return_value=True)
        self._pp_send_dict_to_next_stage = Mock(return_value=[])
        self.enable_overlap = False
        self.enable_staging = False
        self.chunked_req = None


def _make_batch_and_result(reqs, next_token_ids):
    forward_mode = SimpleNamespace(is_prebuilt=lambda: False, is_idle=lambda: False)
    batch = SimpleNamespace(
        reqs=reqs,
        chunked_req=None,
        forward_mode=forward_mode,
        return_logprob=False,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )
    result = SimpleNamespace(
        logits_output=None,
        next_token_ids=torch.tensor(next_token_ids, dtype=torch.int64),
        extend_input_len_per_req=None,
        extend_logprob_start_len_per_req=None,
        copy_done=None,
        auxiliary_host_output=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        kv_weight_version_record=None,
        next_draft_input=None,
        can_run_cuda_graph=False,
    )
    return batch, result


class TestPP2EarlySendAndGrammar(unittest.TestCase):
    def test_stash_gated_on_flag_and_prefill_mode(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        req = _FakeReq()
        batch, _ = _make_batch_and_result([req], [42])
        pp_out = SimpleNamespace(tensors={"next_token_ids": torch.tensor([42])})
        ev = Mock()

        # Default False: never stashes
        q = deque([(ev, pp_out)])
        sched._pp_send_output_to_next_stage(0, [batch], q, None)
        self.assertIsNone(sched._pp1_early_send_pending)

        # Enabled but non-prefill mode: does not stash
        sched.disaggregation_mode = DisaggregationMode.NULL
        with envs.SGLANG_PP2_EARLY_SEND_KV.override(True):
            q = deque([(ev, pp_out)])
            sched._pp_send_output_to_next_stage(0, [batch], q, None)
            self.assertIsNone(sched._pp1_early_send_pending)

        # Enabled + PREFILL mode: stashes tuple
        sched.disaggregation_mode = DisaggregationMode.PREFILL
        with envs.SGLANG_PP2_EARLY_SEND_KV.override(True):
            q = deque([(ev, pp_out)])
            sched._pp_send_output_to_next_stage(0, [batch], q, None)
            self.assertEqual(sched._pp1_early_send_pending, (batch, ev, pp_out))

    def test_pp0_early_send_sends_non_final_chunk_once(self):
        sched = _PPDisaggScheduler(is_first_rank=True, is_last_rank=False)
        ok_req = _FakeReq("ok")
        chunked = _FakeReq("chunked")
        pending = _FakeReq("pending", pending_bootstrap=True)
        discarded = _FakeReq("discarded", discard_output_reason=FINISH_ABORT("dropped"))
        batch, _ = _make_batch_and_result([ok_req, chunked, pending, discarded], [1, 2, 3, 4])
        batch.chunked_req = chunked
        fwd_event = Mock()
        sched.mbs[0] = batch
        sched.mb_metadata[0] = SimpleNamespace(forward_done=fwd_event)

        with patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
            return_value=SimpleNamespace(disaggregation_decode_allocation_policy="early"),
        ):
            sched._pp_run_early_kv_send(mb_id=1)
            fwd_event.synchronize.assert_called_once()
            sched.send_kv_chunk.assert_called_once_with(ok_req, last_chunk=False)
            self.assertTrue(getattr(ok_req, "_pp0_early_data_sent", False))

            # Calling again does not duplicate the send
            sched._pp_run_early_kv_send(mb_id=1)
            self.assertEqual(sched.send_kv_chunk.call_count, 1)

    def test_pp1_early_send_grammar_success_and_value_error_fallback(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        good_grammar = SimpleNamespace(accept_token=Mock(), finished=False)
        bad_grammar = SimpleNamespace(
            accept_token=Mock(side_effect=ValueError("invalid token")),
            finished=False,
        )
        req_plain = _FakeReq("plain")
        req_good_g = _FakeReq("good_g", grammar=good_grammar)
        req_bad_g = _FakeReq("bad_g", grammar=bad_grammar)

        batch, result = _make_batch_and_result(
            [req_plain, req_good_g, req_bad_g], [10, 20, 30]
        )
        ev = Mock()
        pp_out = SimpleNamespace(tensors={"next_token_ids": torch.tensor([10, 20, 30])})
        sched._pp1_early_send_pending = (batch, ev, pp_out)

        disagg_cfg = SimpleNamespace(disaggregation_decode_allocation_policy="early")
        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                return_value=disagg_cfg,
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=disagg_cfg,
            ),
            envs.SGLANG_PP2_EARLY_SEND_KV.override(True),
            envs.SGLANG_PP2_EARLY_SEND_GRAMMAR.override(True),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
            ev.synchronize.assert_called_once()
            self.assertIsNone(sched._pp1_early_send_pending)

            # Plain + good grammar sent early; bad grammar fell back
            self.assertEqual(req_plain.output_ids, [10])
            self.assertEqual(req_good_g.output_ids, [20])
            self.assertEqual(req_bad_g.output_ids, [])
            self.assertTrue(getattr(req_plain, "_pp_early_kv_sent", False))
            self.assertTrue(getattr(req_good_g, "_pp_early_kv_sent", False))
            self.assertTrue(getattr(req_good_g, "_pp_early_grammar_accepted", False))
            self.assertFalse(getattr(req_bad_g, "_pp_early_kv_sent", False))
            self.assertEqual(sched.send_kv_chunk.call_count, 2)
            good_grammar.accept_token.assert_called_once_with(20)
            bad_grammar.accept_token.assert_called_once_with(30)

            # Subsequent process_batch_result_disagg_prefill must NOT duplicate
            # output_ids, grammar.accept_token, send_kv_chunk, or timestamps,
            # and MUST abort req_bad_g via the standard grammar-error path.
            sched.process_batch_result_disagg_prefill(batch, result)
            self.assertEqual(req_plain.output_ids, [10])
            self.assertEqual(req_good_g.output_ids, [20])
            self.assertEqual(req_bad_g.output_ids, [30])
            good_grammar.accept_token.assert_called_once_with(20)
            self.assertEqual(bad_grammar.accept_token.call_count, 2)
            self.assertEqual(sched.send_kv_chunk.call_count, 2)
            self.assertEqual(req_plain.time_stats.transfer_queue_entry, 1)
            self.assertEqual(req_good_g.time_stats.transfer_queue_entry, 1)
            self.assertIsInstance(req_bad_g.finished_reason, FINISH_ABORT)
            self.assertEqual(
                list(sched.disagg_prefill_transfer_queue), [req_plain, req_good_g]
            )
            sched.output_streamer.stream_output.assert_called_once_with([req_bad_g], False)

    def test_pp1_skips_grammar_when_grammar_flag_disabled(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        grammar = SimpleNamespace(accept_token=Mock(), finished=False)
        req_g = _FakeReq("g", grammar=grammar)
        batch, _ = _make_batch_and_result([req_g], [99])
        sched._pp1_early_send_pending = (
            batch,
            Mock(),
            SimpleNamespace(tensors={"next_token_ids": torch.tensor([99])}),
        )
        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
            envs.SGLANG_PP2_EARLY_SEND_KV.override(True),
            envs.SGLANG_PP2_EARLY_SEND_GRAMMAR.override(False),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
        grammar.accept_token.assert_not_called()
        sched.send_kv_chunk.assert_not_called()
        self.assertEqual(req_g.output_ids, [])

    def test_prefill_complete_policy_skips_early_send(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        req = _FakeReq("r")
        batch, _ = _make_batch_and_result([req], [7])
        sched._pp1_early_send_pending = (
            batch,
            Mock(),
            SimpleNamespace(tensors={"next_token_ids": torch.tensor([7])}),
        )
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_allocation_policy="prefill_complete"
            ),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
        self.assertIsNone(sched._pp1_early_send_pending)
        sched.send_kv_chunk.assert_not_called()


class TestPP0EarlyHttpResponse(unittest.TestCase):
    def test_default_off_does_not_stream_early(self):
        sched = _PPDisaggScheduler(is_first_rank=True, is_last_rank=False)
        req = _FakeReq("r1")
        batch, result = _make_batch_and_result([req], [5])
        with (
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_parallel",
                return_value=SimpleNamespace(pp_size=2),
            ),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)
        self.assertFalse(req.finished())
        sched.output_streamer.stream_output.assert_not_called()
        self.assertEqual(list(sched.disagg_prefill_transfer_queue), [req])

    def test_enabled_on_pp0_streams_only_eligible_reqs_and_keeps_transfer_queue(self):
        sched = _PPDisaggScheduler(is_first_rank=True, is_last_rank=False)
        eligible = _FakeReq("ok")
        ineligible_cases = [
            _FakeReq("pending", pending_bootstrap=True),
            _FakeReq("fake_host", bootstrap_host=FAKE_BOOTSTRAP_HOST),
            _FakeReq("beam", beam_group=object()),
            _FakeReq("routed", return_routed_experts=True),
            _FakeReq("hidden", return_hidden_states=True),
            _FakeReq("topk", return_indexer_topk=True),
            _FakeReq("already_output", finished_output=True),
        ]
        reqs = [eligible, *ineligible_cases]
        batch, result = _make_batch_and_result(reqs, list(range(len(reqs))))

        with (
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_parallel",
                return_value=SimpleNamespace(pp_size=2),
            ),
            envs.SGLANG_PP0_EARLY_HTTP_RESPONSE.override(True),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)

        self.assertIsInstance(eligible.finished_reason, FINISH_LENGTH)
        self.assertEqual(eligible.time_stats.completion, 1)
        for bad in ineligible_cases:
            self.assertFalse(bad.finished(), f"{bad.rid} should not finish early")
        sched.output_streamer.stream_output.assert_called_once_with(
            [eligible], False, None
        )
        # All requests stay in transfer queue for 3-slot PP consensus KV release
        self.assertEqual(len(sched.disagg_prefill_transfer_queue), len(reqs))

    def test_disabled_on_pp1_or_pp_size_1(self):
        for is_first, pp_size in ((False, 2), (True, 1)):
            with self.subTest(is_first=is_first, pp_size=pp_size):
                sched = _PPDisaggScheduler(
                    is_first_rank=is_first, is_last_rank=not is_first, pp_size=pp_size
                )
                req = _FakeReq("r")
                batch, result = _make_batch_and_result([req], [1])
                with (
                    patch(
                        "sglang.srt.disaggregation.prefill.get_disagg",
                        return_value=SimpleNamespace(
                            disaggregation_decode_allocation_policy="early"
                        ),
                    ),
                    patch(
                        "sglang.srt.disaggregation.prefill.get_parallel",
                        return_value=SimpleNamespace(pp_size=pp_size),
                    ),
                    envs.SGLANG_PP0_EARLY_HTTP_RESPONSE.override(True),
                ):
                    sched.process_batch_result_disagg_prefill(batch, result)
                self.assertFalse(req.finished())
                sched.output_streamer.stream_output.assert_not_called()

    def test_helper_rejects_logprob_and_sampling_mask_and_finished(self):
        self.assertTrue(
            SchedulerDisaggregationPrefillMixin._can_send_pp0_early_http_response(
                _FakeReq()
            )
        )
        for kw in (
            dict(return_logprob=True),
            dict(return_sampling_mask=True),
            dict(finished_reason=FINISH_LENGTH(length=0)),
        ):
            self.assertFalse(
                SchedulerDisaggregationPrefillMixin._can_send_pp0_early_http_response(
                    _FakeReq(**kw)
                )
            )


class _HiCacheEarlySendScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, *, enable_staging=False, enable_overlap=False, cache_owned=True, h2d_on_current=False, ack_queue=()):
        self.recorded_streams = []
        self.h2d_stream = object()
        self.cur_stream = object()
        self.forward_stream = object()

        class _Event:
            def record(ev_self, stream):
                self.recorded_streams.append(stream)

        self._event_cls = _Event
        self.device_module = SimpleNamespace(
            Event=_Event,
            current_stream=lambda: self.cur_stream,
        )
        self.enable_staging = enable_staging
        self.enable_overlap = enable_overlap
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=64)
        self.tree_cache = SimpleNamespace(
            load_back_is_cache_owned=lambda: cache_owned,
            cache_controller=SimpleNamespace(
                ack_load_queue=list(ack_queue),
                l2_transfer_engine=SimpleNamespace(
                    host_to_device_stream=self.h2d_stream,
                    _h2d_on_current_stream=h2d_on_current,
                ),
            ),
        )
        self.send_kv_chunk = Mock()


class TestHiCacheHostPrefixEarlySend(unittest.TestCase):
    def test_default_flag_off_preserves_blocking_and_overlap_contract(self):
        sched = _HiCacheEarlySendScheduler()
        self.assertIsNone(sched._record_hicache_prefix_early_send_event(True))
        req = _FakeReq(prefix_len=256, host_hit_length=128)
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            sched.maybe_send_cached_prefix_chunk(req, allow_send=False)
        sched.send_kv_chunk.assert_not_called()

        # Existing enable_overlap behavior retains _early_send_wait_event for sender
        overlap_sched = _HiCacheEarlySendScheduler(enable_overlap=True)
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            overlap_sched.maybe_send_cached_prefix_chunk(req, allow_send=True)
        self.assertIsInstance(
            req.disagg_kv_sender._early_send_wait_event, overlap_sched._event_cls
        )
        overlap_sched.send_kv_chunk.assert_called_once_with(
            req, last_chunk=False, end_idx=128
        )

    def test_enabled_records_h2d_event_and_clears_in_finally(self):
        sched = _HiCacheEarlySendScheduler()
        req = _FakeReq(
            prefix_len=320,
            host_hit_length=192,
            kv=SimpleNamespace(cache_protected_len=256),
        )
        seen_event_during_send = []

        def _capture_send(r, last_chunk=False, end_idx=None):
            seen_event_during_send.append(
                (r.disagg_kv_sender._early_send_wait_event, last_chunk, end_idx)
            )

        sched.send_kv_chunk = Mock(side_effect=_capture_send)
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            ev = sched._record_hicache_prefix_early_send_event(load_pending=True)
            self.assertIsNotNone(ev)
            self.assertEqual(sched.recorded_streams, [sched.h2d_stream])
            sched.maybe_send_cached_prefix_chunk(
                req, allow_send=True, load_wait_event=ev
            )

        # Clamped to min(prefix_len=320, cache_protected_len=256) == 256
        self.assertEqual(seen_event_during_send, [(ev, False, 256)])
        # Cleared in finally block after send
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)

        # Still cleared in finally even if send_kv_chunk raises
        sched.send_kv_chunk = Mock(side_effect=RuntimeError("rdma err"))
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            with self.assertRaises(RuntimeError):
                sched.maybe_send_cached_prefix_chunk(
                    req, allow_send=True, load_wait_event=ev
                )
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)

    def test_event_guards_for_staging_overlap_unowned_and_current_stream(self):
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            self.assertIsNone(
                _HiCacheEarlySendScheduler(enable_staging=True)._record_hicache_prefix_early_send_event(True)
            )
            self.assertIsNone(
                _HiCacheEarlySendScheduler(enable_overlap=True)._record_hicache_prefix_early_send_event(True)
            )
            self.assertIsNone(
                _HiCacheEarlySendScheduler(cache_owned=False)._record_hicache_prefix_early_send_event(True)
            )
            self.assertIsNone(
                _HiCacheEarlySendScheduler()._record_hicache_prefix_early_send_event(False)
            )
            # ack_load_queue non-empty with _h2d_on_current_stream=True uses current_stream
            cur_sched = _HiCacheEarlySendScheduler(
                h2d_on_current=True, ack_queue=[object()]
            )
            ev = cur_sched._record_hicache_prefix_early_send_event(False)
            self.assertIsNotNone(ev)
            self.assertEqual(cur_sched.recorded_streams, [cur_sched.cur_stream])


class TestDSATopkV2ZeroCopy(unittest.TestCase):
    def _meta(self, **overrides):
        base = dict(
            force_unfused_topk=False,
            topk_transform_method=TopkTransformMethod.RAGGED,
            topk_backend=DSATopKBackend.SGL_KERNEL,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_full_and_chunked_predicates(self):
        offset = torch.zeros(4, dtype=torch.int32)
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
        ):
            self.assertTrue(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                )
            )
            self.assertTrue(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                    topk_offset_override=offset,
                    batch_idx_list=None,
                    require_offset_override=True,
                )
            )
            # Each negative precondition disables zero-copy ks=None
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=False,
                    metadata=self._meta(),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(force_unfused_topk=True),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(topk_transform_method=TopkTransformMethod.PAGED),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(topk_backend=DSATopKBackend.FLASHINFER),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                    topk_offset_override=None,
                    batch_idx_list=None,
                    require_offset_override=True,
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                    topk_offset_override=offset,
                    batch_idx_list=[0, 1],
                    require_offset_override=True,
                )
            )

        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
        ):
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                )
            )

        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
            envs.SGLANG_DSA_FUSE_TOPK.override(False),
        ):
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                )
            )


if __name__ == "__main__":
    unittest.main()

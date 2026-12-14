"""Kimi text and multimodal models expose the same initial expert layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3LinearForCausalLM,
    KimiK3MoE,
)
from sglang.srt.runtime_context import get_context, get_exec
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestKimiK3ExpertPlacement(CustomTestCase):
    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args(
            enable_eplb=False, ep_num_redundant_experts=0
        )
        scope.install()
        self.addCleanup(scope.restore)

    def test_text_and_multimodal_metadata(self):
        config = KimiLinearConfig(
            num_hidden_layers=93, num_experts=896, num_expert_group=1
        )
        with get_exec().moe.override(enable_eplb=False, ep_num_redundant_experts=0):
            text = KimiK3LinearForCausalLM.get_model_config_for_expert_location(config)
            multimodal = (
                KimiK3ForConditionalGeneration.get_model_config_for_expert_location(
                    SimpleNamespace(text_config=config)
                )
            )
        self.assertEqual(text, multimodal)
        self.assertEqual(
            (text.num_layers, text.num_logical_experts, text.num_groups), (93, 896, 1)
        )

    def test_get_moe_weights_filters_local_expert_parameters(self):
        moe = object.__new__(KimiK3MoE)
        local_w13 = torch.nn.Parameter(torch.randn(114, 16, 8))
        local_w2 = torch.nn.Parameter(torch.randn(114, 8, 8))
        global_scale = torch.nn.Parameter(torch.randn(114))
        global_scale._sglang_require_global_experts = True
        correction_bias = torch.nn.Parameter(torch.zeros(114))
        scalar_param = torch.nn.Parameter(torch.tensor(1.0))

        fake_experts = SimpleNamespace(
            num_local_experts=114,
            named_parameters=lambda: [
                ("w13_weight", local_w13),
                ("w2_weight", local_w2),
                ("global_scale", global_scale),
                ("correction_bias", correction_bias),
                ("scalar_param", scalar_param),
            ],
        )
        moe.experts = fake_experts
        weights = moe.get_moe_weights()
        self.assertEqual(len(weights), 2)
        self.assertTrue(torch.equal(weights[0], local_w13.data))
        self.assertTrue(torch.equal(weights[1], local_w2.data))

    def test_multimodal_wrapper_forwards_routed_experts_weights(self):
        expected = {1: [torch.zeros(4, 2, 2)]}
        wrapper = object.__new__(KimiK3ForConditionalGeneration)
        wrapper.language_model = SimpleNamespace(
            routed_experts_weights_of_layer=expected
        )
        self.assertIs(wrapper.routed_experts_weights_of_layer, expected)

    def test_redundant_experts_included_in_moe_instantiation(self):
        config = KimiLinearConfig(
            num_hidden_layers=2,
            num_experts=16,
            num_experts_per_token=2,
            num_expert_group=1,
            topk_group=1,
            num_shared_experts=0,
        )
        captured = {}

        class _CaptureExperts(torch.nn.Module):
            should_fuse_routed_scaling_factor_in_topk = False
            runner_backend = None
            routing_method_type = None

            def __init__(self, **kwargs):
                super().__init__()
                captured.update(kwargs)

        with (
            get_exec().moe.override(enable_eplb=True, ep_num_redundant_experts=8),
            patch(
                "sglang.srt.models.kimi_k3.get_moe_impl_class",
                return_value=_CaptureExperts,
            ),
            patch("sglang.srt.models.kimi_k3.MoEGate"),
            patch("sglang.srt.models.kimi_k3.TopK"),
        ):
            moe = KimiK3MoE(config)
        self.assertEqual(moe.num_redundant_experts, 8)
        self.assertEqual(captured["num_experts"], 24)


if __name__ == "__main__":
    unittest.main()

from paiton_vllm_plugin.inkling2.cache_plan import cache_bytes, fixed_bytes, max_context_tokens, plan

GIB = 1 << 30


def test_matches_vllm_refusal_numbers():
    # vLLM 0.32: "32.49 GiB KV cache is needed" for 1,000,000 tokens, max_num_batched_tokens 1024 (2,048 in flight)
    # (its "needed" leaves out the null block, which it takes off the available memory instead)
    assert round((cache_bytes(1_000_000, 1, 1024) - plan(batched_tokens=1024)[3]) / GIB, 2) == 32.49
    assert round(fixed_bytes(1024) / GIB, 2) == 1.98
    assert round(fixed_bytes(256) / 1e9, 2) == 0.66
    # With the conv groups' sparse blocks (start bs-plan4-a, 29 Nov 2026): "31.08 GiB KV cache is needed"; with
    # "Available KV cache memory: 10.44 GiB" the "estimated maximum model length is 323712".
    tail = dict(conv_tail=True)
    assert round((cache_bytes(1_000_000, 1, 1024, **tail) - plan(batched_tokens=1024, **tail)[3]) / GIB, 2) == 31.08
    assert abs(max_context_tokens(10.44 * GIB, 1, 1024, **tail) - 323_712) < 176  # the log line rounds to 0.01 GiB = 164 tokens
    assert round(fixed_bytes(1024, **tail) / GIB, 2) == 0.56
    assert round(fixed_bytes(256, **tail) / 1e9, 2) == 0.35


def test_matches_vllm_autofit_with_drafter():
    # image c6: "Available KV cache memory: 8.3 GiB", "GPU KV cache size: 206,637 tokens", 12 groups
    assert abs(max_context_tokens(8.3 * GIB, 1, 512, drafter=True) - 206_637) < 64
    # start bs-plan4-b (pf2 + sparse conv blocks): "Available KV cache memory: 9.93 GiB", "GPU KV cache size: 276,127
    # tokens". 0.01 GiB of the log line = 146 tokens.
    assert abs(max_context_tokens(9.93 * GIB, 1, 512, drafter=True, conv_tail=True) - 276_127) < 160
    assert plan(drafter=True)[2] == 12


def test_dflash2_draft_bucket_pads_no_group():
    # image c10 with the DFlash2 drafter: "Available KV cache memory: 8.0 GiB" (7.99), "GPU KV cache size: 223,805 tokens"
    assert plan(drafter="dflash2")[:1] + plan(drafter="dflash2")[2:3] == (32768.0, 13)
    assert abs(max_context_tokens(7.99 * GIB, 1, 512, drafter="dflash2") - 223_805) < 256
    # start bs-plan4-c (pf2 + sparse conv blocks, DFlash2 drafter): "Available KV cache memory: 9.7 GiB", "GPU KV cache
    # size: 301,535 tokens"
    assert abs(max_context_tokens(9.7 * GIB, 1, 512, drafter="dflash2", conv_tail=True) - 301_535) < 176


def test_packed_formats():
    # a lone bf16 full draft layer next to packed target visits: one group per layer
    assert plan("kv4", True, None)[2] == 99
    # image c6 with --kv-cache fp8 (job p2-kv2): "GPU KV cache size: 469,595 tokens", 13 groups
    assert abs(max_context_tokens(8.3 * GIB, 1, 512, kv="fp8", drafter=True, draft_window=1024) - 469_595) < 64
    # start bs-plan4-d (pf2 + sparse conv blocks, --kv-cache fp8): "Available KV cache memory: 9.93 GiB", "GPU KV cache
    # size: 620,446 tokens". 0.01 GiB of the log line = 328 tokens.
    assert abs(max_context_tokens(9.93 * GIB, 1, 512, kv="fp8", drafter=True, draft_window=1024, conv_tail=True)
               - 620_446) < 344
    assert plan("fp8", True, 1024)[2] == 13
    # format 4: 4 pages of 16,896 bytes per block of 64 tokens (vLLM pads the window and conv pages to 67,584)
    per_token, _, groups, _ = plan("kv4", True, 1024)
    assert (round(per_token), groups) == (8448, 13)


def test_null_block_of_the_16gb_profile():
    # vLLM 0.32, 25 Nov (G2, 32K, drafter, 256 tokens a step): 1,954,086,912 B of cache "is less than needed", the
    # estimated maximum model length is 32,752: it holds one pool block back.
    old = 1_954_086_912
    assert cache_bytes(32_752, 1, 256, drafter=True) <= old < cache_bytes(32_768, 1, 256, drafter=True)
    assert cache_bytes(32_768, 1, 256, drafter=True) - old == plan(drafter=True, batched_tokens=256)[3]


def test_null_block_with_sparse_conv_blocks():
    # The same sizes with the sparse conv blocks (not what the 16 GB profile serves), vLLM 0.32, 29 Nov:
    # 1,600,782,336 B of cache start with 32,768 tokens; with 1,600,192,512 B the cache "is less than needed" and the
    # estimated maximum model length is 32,752.
    short, kw = 1_600_192_512, dict(drafter=True, conv_tail=True)
    assert cache_bytes(32_768, 1, 256, **kw) == 1_600_782_336
    assert cache_bytes(32_752, 1, 256, **kw) <= short < cache_bytes(32_768, 1, 256, **kw)
    assert cache_bytes(32_768, 1, 256, **kw) - short == plan(batched_tokens=256, **kw)[3]


def test_max_context_is_the_inverse():
    for budget, requests, batched in ((10 * GIB, 1, 256), (11 * GIB, 4, 256), (2 * GIB, 1, 1024)):
        tokens = max_context_tokens(budget, requests, batched)
        assert tokens % 16 == 0
        assert cache_bytes(tokens, requests, batched) <= budget < cache_bytes(tokens + 16, requests, batched) or tokens == 0

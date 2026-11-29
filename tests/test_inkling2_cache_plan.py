from paiton_vllm_plugin.inkling2.cache_plan import cache_bytes, fixed_bytes, max_context_tokens, plan

GIB = 1 << 30


def test_matches_vllm_refusal_numbers():
    # vLLM 0.32 with the conv groups' sparse blocks (start bs-plan4-a, 29 Nov 2026): "31.08 GiB KV cache is needed" for
    # 1,000,000 tokens, max_num_batched_tokens 1024 (2,048 in flight); with "Available KV cache memory: 10.44 GiB" the
    # "estimated maximum model length is 323712". (Its "needed" leaves out the null block, which it takes off the
    # available memory instead. Before the sparse blocks: 32.49 GiB, fixed part 1.98 GiB.)
    assert round((cache_bytes(1_000_000, 1, 1024) - plan(batched_tokens=1024)[3]) / GIB, 2) == 31.08
    assert abs(max_context_tokens(10.44 * GIB, 1, 1024) - 323_712) < 176  # the log line rounds to 0.01 GiB = 164 tokens
    assert round(fixed_bytes(1024) / GIB, 2) == 0.56
    assert round(fixed_bytes(256) / 1e9, 2) == 0.35


def test_matches_vllm_autofit_with_drafter():
    # start bs-plan4-b (pf2 + sparse conv blocks): "Available KV cache memory: 9.93 GiB", "GPU KV cache size: 276,127
    # tokens", 12 groups (image c6 before the conv tail: 8.3 GiB, 206,637). 0.01 GiB of the log line = 146 tokens.
    assert abs(max_context_tokens(9.93 * GIB, 1, 512, drafter=True) - 276_127) < 160
    assert plan(drafter=True)[2] == 12


def test_dflash2_draft_bucket_pads_no_group():
    # start bs-plan4-c (pf2 + sparse conv blocks, DFlash2 drafter): "Available KV cache memory: 9.7 GiB", "GPU KV cache
    # size: 301,535 tokens" (image c10: 7.99 GiB, 223,805)
    assert plan(drafter="dflash2")[:1] + plan(drafter="dflash2")[2:3] == (32768.0, 13)
    assert abs(max_context_tokens(9.7 * GIB, 1, 512, drafter="dflash2") - 301_535) < 176


def test_packed_formats():
    # a lone bf16 full draft layer next to packed target visits: one group per layer
    assert plan("kv4", True, None)[2] == 99
    # start bs-plan4-d (pf2 + sparse conv blocks, --kv-cache fp8): "Available KV cache memory: 9.93 GiB", "GPU KV cache
    # size: 620,446 tokens", 13 groups (image c6: 8.3 GiB, 469,595). 0.01 GiB of the log line = 328 tokens.
    assert abs(max_context_tokens(9.93 * GIB, 1, 512, kv="fp8", drafter=True, draft_window=1024) - 620_446) < 344
    assert plan("fp8", True, 1024)[2] == 13
    # format 4: 4 pages of 16,896 bytes per block of 64 tokens (vLLM pads the window and conv pages to 67,584)
    per_token, _, groups, _ = plan("kv4", True, 1024)
    assert (round(per_token), groups) == (8448, 13)


def test_null_block_of_the_16gb_profile():
    # vLLM 0.32, 29 Nov (32K, bf16 cache, drafter, 256 tokens a step, sparse conv blocks): 1,600,782,336 B of cache
    # start with 32,768 tokens; with 1,600,192,512 B the cache "is less than needed" and the estimated maximum model
    # length is 32,752: vLLM holds one pool block back.
    short = 1_600_192_512
    assert cache_bytes(32_768, 1, 256, drafter=True) == 1_600_782_336
    assert cache_bytes(32_752, 1, 256, drafter=True) <= short < cache_bytes(32_768, 1, 256, drafter=True)
    assert cache_bytes(32_768, 1, 256, drafter=True) - short == plan(drafter=True, batched_tokens=256)[3]


def test_max_context_is_the_inverse():
    for budget, requests, batched in ((10 * GIB, 1, 256), (11 * GIB, 4, 256), (2 * GIB, 1, 1024)):
        tokens = max_context_tokens(budget, requests, batched)
        assert tokens % 16 == 0
        assert cache_bytes(tokens, requests, batched) <= budget < cache_bytes(tokens + 16, requests, batched) or tokens == 0

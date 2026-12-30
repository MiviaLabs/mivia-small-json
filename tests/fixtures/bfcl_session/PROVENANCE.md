# BFCL multi-turn fixture slice — provenance

Source: Gorilla `berkeley-function-call-leaderboard`, BFCL v4 multi-turn
splits, fetched 2026-12-22 from
`https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data`
(the same URLs `scripts/build_tool_match_corpus.py` caches under `/tmp/`).

License: Apache-2.0 (the corpus the repo already trains on; see the BFCL
block in `scripts/build_tool_match_corpus.py` and the
`data/incoming/external/bfcl/` entries in `data/real/PROVENANCE.md`).

Slice rule (deterministic, content unchanged — files are raw upstream
lines): conversation numbers 0-9 of each question split (the three
multi-turn splits carry the same 200 conversations under per-split id
prefixes, so numbering is aligned across splits), the matching answer
entries selected by id, and all eight `multi_turn_func_doc` class files.
The slice exists so `tests/test_session_conditioning.py` exercises the real
merge-rule builder in CI and clean clones instead of skipping on
`/tmp/bfcl_v4_*` caches. 148 KB total.

Upstream consumers: `scripts/build_tool_match_corpus.py` (the full-dump
builder; this slice is a test fixture only and is NEVER a training input —
`data/heldout` and `data/wild` rules do not apply, but the corpus builder
must keep fetching its own full dumps from its own cache).

sha256:
- questions/BFCL_v4_multi_turn_base.json afaa87a569fadd9fa6dca6f60da54b5333c3240a287872cbccc7efc2d3fd6c2c
- questions/BFCL_v4_multi_turn_miss_func.json 1c32bcb71ba14a2a9303b28eb1ada42e0f362faff576d036487388ff1f7a153e
- questions/BFCL_v4_multi_turn_miss_param.json 0b36c54ec396b751fede3a5371f8fb5c19fdb9bb9e0d27c49cf0e6afb13bc69e
- answers/BFCL_v4_multi_turn_base.json ffc2acef5f1aa0f6fe7ea143d982f6a68fc26e0671eb6a9c9cedac4655bb4465
- answers/BFCL_v4_multi_turn_miss_func.json eb7213ec5f67175d8e5b8b4bc314c6e791c6a16f2b459623fa337fd728559b2f
- answers/BFCL_v4_multi_turn_miss_param.json 0eff3761c695457d7abbd159f5368f742d3fbc37c21449f9122770ccbf9700f8
- func_doc/gorilla_file_system.json c4c1b741c71e2a17c97a5dc9c4a91d89978c4eaece56494d14272d5df6c650e9
- func_doc/math_api.json 83fa31708c89442bdcf12ac4dfbe3be8663ec9183a1b1524a9fda98164bc7e0b
- func_doc/message_api.json 4d58ea933a5d2b280d7a52366617fb47fecd333d7b0e08e724db6fa12fb5f847
- func_doc/posting_api.json 87f9fc404a06e4107d7c366f1399c596440e84c16cb119faf374b2f532d86e8b
- func_doc/ticket_api.json 31324e0380782664fe82ba05bd23517808ad55692b45a5fe7c3d4d395fe4f0f8
- func_doc/trading_bot.json 1a7933fd8f0cb8fbec38aeae05cb8c24132747cad4904fe1c13ac3d01fc22c2d
- func_doc/travel_booking.json f17b950c13adddf41d0848077df58788252e4c2e7cad5cfa71c8c4bf04f57b26
- func_doc/vehicle_control.json 0c8a66292844874ef7b168f343bc394d8615d2d9e1f4387999a9ee23011eac78

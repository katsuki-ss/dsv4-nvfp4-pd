"""Bounded gateway-side estimates of blocks warmed on each vLLM replica."""

from collections import OrderedDict
from hashlib import blake2b
import json
from struct import Struct, error as StructError


BLOCK_SIZE = 16
MAX_BLOCKS = 512
TTL_SECONDS = 60
_TOKEN_BLOCK = Struct(f"!{BLOCK_SIZE}I")


def fingerprint_blocks(token_ids, *, model=None, cache_salt=None, block_size=BLOCK_SIZE):
    """Hash complete token blocks in order, including their preceding context."""
    if (model is not None and not isinstance(model, str)) or (
            cache_salt is not None and (not isinstance(cache_salt, str) or not cache_salt)):
        return ()
    packer = _TOKEN_BLOCK if block_size == BLOCK_SIZE else Struct(f"!{block_size}I")
    namespace = json.dumps([model, cache_salt], ensure_ascii=True, separators=(",", ":")).encode()
    prefix = blake2b(namespace, digest_size=16).digest()
    blocks = []
    stop = min(len(token_ids) // block_size, MAX_BLOCKS) * block_size
    for i in range(0, stop, block_size):
        try:
            block = packer.pack(*token_ids[i:i + block_size])
        except StructError:
            return ()
        prefix = blake2b(prefix + block, digest_size=16).digest()
        blocks.append(prefix)
    return tuple(blocks)


class PrefixIndex:
    def __init__(self, sides, block_size=BLOCK_SIZE):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("prefix block size must be a positive integer")
        self.block_size = block_size
        self.blocks = {side: OrderedDict() for side in sides}
        self.generations = dict.fromkeys(sides, 0)

    def reset(self, side):
        self.generations[side] += 1
        self.blocks[side].clear()

    def remember(self, side, generation, fingerprints, now):
        if self.generations[side] != generation:
            return
        warmed = self.blocks[side]
        for key in fingerprints:
            warmed[key] = now
            warmed.move_to_end(key)
        while len(warmed) > MAX_BLOCKS:
            warmed.popitem(last=False)

    def estimate(self, fingerprints, prompt_tokens, now):
        # vLLM needs one uncached token to produce the next-token logits.
        reusable = fingerprints[:max(0, (prompt_tokens - 1) // self.block_size)]
        matches = {}
        for side, warmed in self.blocks.items():
            count = 0
            for key in reusable:
                ready = warmed.get(key)
                if ready is None or now - ready >= TTL_SECONDS:
                    break
                count += self.block_size
            matches[side] = count
        return matches

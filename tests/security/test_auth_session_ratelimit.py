import hashlib
import logging

import pytest

from app.api.errors import APIError
from app.security.auth import API_KEY_PREFIX, Authenticator, generate_api_key, hash_key
from app.security.ratelimit import TokenBucketLimiter
from app.security.session import SESSION_PREFIX, SessionManager


def test_api_key_generation_and_auth():
    key = generate_api_key()
    assert key.startswith(API_KEY_PREFIX) and len(key) > 40
    auth = Authenticator([hash_key(key)], sessions=None)
    principal = auth.authenticate(f"Bearer {key}")
    assert principal.kind == "api_key" and principal.id == hash_key(key)[:8]
    for header in (None, "", "Bearer", "Basic abc", f"Bearer {key}x"):
        with pytest.raises(APIError) as e:
            auth.authenticate(header)
        assert e.value.status == 401


def test_hash_is_sha256_hex():
    assert hash_key("abc") == hashlib.sha256(b"abc").hexdigest()


def test_unauthorized_carries_www_authenticate():
    with pytest.raises(APIError) as e:
        Authenticator([], sessions=None).authenticate(None)
    assert e.value.headers == {"WWW-Authenticate": "Bearer"}


def test_scheme_is_case_insensitive_and_whitespace_tolerant():
    key = generate_api_key()
    auth = Authenticator([hash_key(key)], sessions=None)
    assert auth.authenticate(f"bearer {key}").kind == "api_key"
    assert auth.authenticate(f"Bearer   {key}  ").kind == "api_key"


def test_non_ascii_and_oversized_tokens_are_401_not_500():
    auth = Authenticator([hash_key("x")], sessions=SessionManager(b"k" * 32))
    for token in ("é" * 10, "cvs_é.1.é", "a" * 5000, "cvs_" + "a" * 5000):
        with pytest.raises(APIError) as e:
            auth.authenticate(f"Bearer {token}")
        assert e.value.status == 401


def test_multiple_hashes_for_rotation_and_malformed_ones_are_ignored(caplog):
    k1, k2 = generate_api_key(), generate_api_key()
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        auth = Authenticator([hash_key(k1).upper(), "not-a-hash", "é" * 64, hash_key(k2)], None)
    assert auth.authenticate(f"Bearer {k1}").kind == "api_key"
    assert auth.authenticate(f"Bearer {k2}").kind == "api_key"
    assert any("ignored" in r.getMessage() for r in caplog.records)
    assert "not-a-hash" not in caplog.text


def test_empty_hash_list_rejects_everything():
    with pytest.raises(APIError):
        Authenticator([], None).authenticate("Bearer cvk_live_whatever")


def test_session_issue_verify_expiry_tamper_and_turns():
    now = [1000.0]
    sm = SessionManager(b"k" * 32, ttl_s=60, max_turns=2, clock=lambda: now[0])
    token, exp = sm.issue()
    assert token.startswith(SESSION_PREFIX) and exp == 1060
    assert sm.verify(token) == sm.verify(token)  # 2 turnos permitidos
    with pytest.raises(APIError) as e:
        sm.verify(token)
    assert e.value.code == "session_exhausted"
    tampered = token[:-2] + ("AA" if not token.endswith("AA") else "BB")
    with pytest.raises(APIError):
        sm.verify(tampered)
    token2, _ = sm.issue()
    now[0] += 61
    with pytest.raises(APIError) as e2:
        sm.verify(token2)
    assert e2.value.code == "session_expired"


def test_session_rejects_forged_expiry_and_foreign_key():
    now = [1000.0]
    sm = SessionManager(b"k" * 32, ttl_s=60, clock=lambda: now[0])
    other = SessionManager(b"z" * 32, ttl_s=60, clock=lambda: now[0])
    token, _ = sm.issue()
    sid, _exp, sig = token[len(SESSION_PREFIX) :].split(".")
    forged = f"{SESSION_PREFIX}{sid}.{9999999999}.{sig}"  # alarga la vida sin la clave
    for bad in (forged, other.issue()[0], "cvs_", "cvs_a.b", "cvs_a.b.c.d"):
        with pytest.raises(APIError) as e:
            sm.verify(bad)
        assert e.value.code == "invalid_session"


def test_session_counters_are_per_session_and_pruned():
    now = [0.0]
    sm = SessionManager(b"k" * 32, ttl_s=10, max_turns=1, clock=lambda: now[0])
    a, _ = sm.issue()
    b, _ = sm.issue()
    assert sm.verify(a) != sm.verify(b)  # contadores independientes
    now[0] = 100.0
    sm._prune()
    assert sm._turns == {}


def test_authenticator_accepts_sessions():
    sm = SessionManager(b"k" * 32)
    token, _ = sm.issue()
    assert Authenticator([], sessions=sm).authenticate(f"Bearer {token}").kind == "web_session"


def test_token_bucket_refills():
    now = [0.0]
    limiter = TokenBucketLimiter(60, burst=2, clock=lambda: now[0])  # 1 token/s
    assert limiter.allow("a") and limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    now[0] += 1.0
    assert limiter.allow("a")


def test_token_bucket_retry_after():
    now = [0.0]
    limiter = TokenBucketLimiter(30, burst=1, clock=lambda: now[0])  # 1 token / 2 s
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.retry_after("a") == 2
    now[0] += 1.5
    assert limiter.retry_after("a") == 1
    assert limiter.retry_after("never-seen") == 1  # mínimo 1 s


def test_token_bucket_memory_is_bounded_even_under_constant_activity():
    now = [0.0]
    limiter = TokenBucketLimiter(60, clock=lambda: now[0], max_keys=100)
    for i in range(1000):  # 1000 claves distintas, todas activas "ahora"
        limiter.allow(f"ip{i}")
        now[0] += 0.001
    assert len(limiter._buckets) <= 100


def test_token_bucket_eviction_keeps_active_throttled_keys():
    now = [0.0]
    limiter = TokenBucketLimiter(60, burst=1, clock=lambda: now[0], max_keys=3)
    limiter.allow("hot")
    assert not limiter.allow("hot")  # "hot" está limitada
    for i in range(10):
        now[0] += 0.01
        limiter.allow(f"x{i}")
        limiter.allow("hot")  # sigue activa: no debe perder su estado
    assert not limiter.allow("hot")


def test_token_bucket_eviction_is_lru_head_only():
    now = [0.0]
    limiter = TokenBucketLimiter(60, burst=1, clock=lambda: now[0], max_keys=3)
    for k in ("a", "b", "c", "d"):
        limiter.allow(k)
        now[0] += 0.01
    assert list(limiter._buckets) == ["b", "c", "d"]  # solo salió la cabeza LRU

"""V2: lock files and write-once JSON records (stage-2 `<file>.sha256` convention)."""

import json

import pytest

from ptx3.lock import LockError, lock_file, publish_staged, require_locked, write_once_json
from sharpness_matters.ptx.corrected.frozen import sha256_file


def _settings(tmp_path):
    path = tmp_path / "common.yaml"
    path.write_text("status: approved\nimg_size: 8\n", encoding="utf-8")
    return path


def test_lock_file_writes_sibling_hash_and_is_idempotent(tmp_path):
    path = _settings(tmp_path)
    digest = lock_file(path)
    hash_file = tmp_path / "common.yaml.sha256"
    assert hash_file.read_text(encoding="utf-8").strip() == digest
    assert digest == sha256_file(path)
    # Same content: no error, no change.
    assert lock_file(path) == digest
    assert hash_file.read_text(encoding="utf-8").strip() == digest


def test_lock_file_rejects_changed_settings(tmp_path):
    path = _settings(tmp_path)
    lock_file(path)
    path.write_text("status: approved\nimg_size: 16\n", encoding="utf-8")
    with pytest.raises(LockError, match="does not match"):
        lock_file(path)


def test_lock_file_rejects_missing_file(tmp_path):
    with pytest.raises(LockError, match="missing"):
        lock_file(tmp_path / "nope.yaml")


def test_require_locked_states(tmp_path):
    path = _settings(tmp_path)
    with pytest.raises(LockError, match="not locked"):
        require_locked(path)
    digest = lock_file(path)
    assert require_locked(path) == digest
    path.write_text("status: approved\nimg_size: 32\n", encoding="utf-8")
    with pytest.raises(LockError, match="hash mismatch"):
        require_locked(path)
    with pytest.raises(LockError, match="does not exist"):
        require_locked(tmp_path / "missing.yaml")


def test_write_once_json_writes_canonical_payload_and_hash(tmp_path):
    path = tmp_path / "records" / "run_meta.json"
    payload = {"b": 2, "a": {"y": 1, "x": 0}}
    digest = write_once_json(path, payload)
    text = path.read_text(encoding="utf-8")
    assert text == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert text.index('"a"') < text.index('"b"')
    assert digest == sha256_file(path)
    assert (tmp_path / "records" / "run_meta.json.sha256").read_text(
        encoding="utf-8"
    ).strip() == digest


def test_write_once_json_same_content_is_noop(tmp_path):
    path = tmp_path / "record.json"
    payload = {"seed": 11, "scores": [0.1, 0.2]}
    first = write_once_json(path, payload)
    second = write_once_json(path, dict(reversed(list(payload.items()))))
    assert first == second
    assert path.read_text(encoding="utf-8") == (
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def test_write_once_json_different_content_raises(tmp_path):
    path = tmp_path / "record.json"
    write_once_json(path, {"seed": 11})
    with pytest.raises(LockError, match="different content"):
        write_once_json(path, {"seed": 22})


def test_write_once_json_completes_missing_hash(tmp_path):
    path = tmp_path / "record.json"
    write_once_json(path, {"seed": 11})
    hash_file = tmp_path / "record.json.sha256"
    digest = hash_file.read_text(encoding="utf-8")
    hash_file.unlink()
    assert write_once_json(path, {"seed": 11}) == digest.strip()
    assert hash_file.read_text(encoding="utf-8") == digest


def test_write_once_json_detects_tampered_record(tmp_path):
    path = tmp_path / "record.json"
    write_once_json(path, {"seed": 11})
    path.write_text('{"seed": 12}\n', encoding="utf-8")
    with pytest.raises(LockError, match="different content"):
        write_once_json(path, {"seed": 11})


def test_write_once_json_detects_tampered_hash(tmp_path):
    path = tmp_path / "record.json"
    write_once_json(path, {"seed": 11})
    (tmp_path / "record.json.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(LockError, match="hash mismatch"):
        write_once_json(path, {"seed": 11})


def test_write_once_json_refuses_a_dangling_hash(tmp_path):
    path = tmp_path / "record.json"
    write_once_json(path, {"seed": 11})
    hash_file = tmp_path / "record.json.sha256"
    locked = hash_file.read_text(encoding="utf-8")
    path.unlink()

    with pytest.raises(LockError, match="record file is missing"):
        write_once_json(path, {"seed": 22})
    # The refused write must leave no new record and must not touch the old lock.
    assert not path.exists()
    assert hash_file.read_text(encoding="utf-8") == locked


def test_empty_lock_file_raises_lockerror_not_indexerror(tmp_path):
    path = _settings(tmp_path)
    hash_file = tmp_path / "common.yaml.sha256"
    hash_file.write_text("", encoding="utf-8")

    with pytest.raises(LockError, match="empty"):
        require_locked(path)
    with pytest.raises(LockError, match="empty"):
        lock_file(path)


def test_write_once_json_refuses_an_empty_lock_file(tmp_path):
    path = tmp_path / "record.json"
    write_once_json(path, {"seed": 11})
    (tmp_path / "record.json.sha256").write_text("\n", encoding="utf-8")

    with pytest.raises(LockError, match="empty"):
        write_once_json(path, {"seed": 11})


def test_publish_staged_rejects_a_different_payload_without_touching_the_published_file(
    tmp_path,
):
    target = tmp_path / "map.npz"
    first = tmp_path / ".first.tmp"
    first.write_bytes(b"payload-one")
    digest = publish_staged(first, target)
    assert (tmp_path / "map.npz.sha256").read_text(encoding="utf-8").strip() == digest

    second = tmp_path / ".second.tmp"
    second.write_bytes(b"payload-two")
    with pytest.raises(LockError, match="left unchanged"):
        publish_staged(second, target)
    assert target.read_bytes() == b"payload-one"
    assert require_locked(target) == digest
    assert not second.exists()

    same = tmp_path / ".same.tmp"
    same.write_bytes(b"payload-one")
    assert publish_staged(same, target) == digest
    assert not same.exists()


def test_publish_staged_serialises_concurrent_writers(tmp_path):
    import threading

    target = tmp_path / "map.npz"
    outcomes = []
    barrier = threading.Barrier(8)

    def _writer(index):
        staged = tmp_path / ".w{}.tmp".format(index)
        staged.write_bytes("payload-{}".format(index).encode())
        barrier.wait()
        try:
            outcomes.append(publish_staged(staged, target))
        except LockError:
            outcomes.append(None)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(value is not None for value in outcomes) == 1
    # exactly one payload won and its sidecar matches the file on disk
    assert require_locked(target) == sha256_file(target)

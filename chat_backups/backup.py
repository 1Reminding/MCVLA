#!/usr/bin/env python3
"""Create a verified, project-scoped snapshot without changing Codex's live data."""
import hashlib
import ctypes
import ctypes.util
import json
import os
import re
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

os.umask(0o077)
workspace = Path(__file__).resolve().parent.parent
backup_root = workspace / 'chat_backups'
source = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex'))).resolve()
started = datetime.now(timezone.utc)
stamp = started.strftime('%Y%m%dT%H%M%S.%fZ')
destination = backup_root / ('codex-' + stamp + '.incomplete')
destination.mkdir()
(destination / 'codex').mkdir()



def read_rollout(path):
    """Read a bounded snapshot; normalize archived Zstandard records to JSONL."""
    with path.open('rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        data = stream.read(size)
    if len(data) != size:
        raise RuntimeError(f'Source shrank while being read: {path}')
    if path.suffix != '.zst':
        return data
    library = ctypes.util.find_library('zstd')
    if not library:
        raise RuntimeError('Reading compressed rollouts requires system libzstd.')
    lib = ctypes.CDLL(library)
    lib.ZSTD_decompressBound.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompressBound.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    lib.ZSTD_getErrorName.restype = ctypes.c_char_p
    bound = lib.ZSTD_decompressBound(data, len(data))
    if bound >= 2**31:
        raise RuntimeError(f'Unsupported decompressed rollout size: {path}: {bound}')
    buffer = ctypes.create_string_buffer(bound)
    size = lib.ZSTD_decompress(buffer, bound, data, len(data))
    if lib.ZSTD_isError(size):
        raise RuntimeError(f'Invalid compressed rollout {path}: {lib.ZSTD_getErrorName(size).decode()}')
    return buffer.raw[:size]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def in_project(cwd):
    return bool(cwd) and Path(cwd).resolve().is_relative_to(workspace)


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def snapshot(name):
    live = sqlite3.connect((source / name).as_uri() + '?mode=ro', uri=True)
    result = sqlite3.connect(':memory:')
    live.backup(result)
    live.close()
    result.row_factory = sqlite3.Row
    return result


state = snapshot('state_5.sqlite')
rows = [dict(row) for row in state.execute('SELECT * FROM threads')]
selected = {row['id'] for row in rows if in_project(row['cwd'])}
rollouts = {}
for folder in ('sessions', 'archived_sessions'):
    for path in (source / folder).rglob('*.jsonl*'):
        if not (path.name.endswith('.jsonl') or path.name.endswith('.jsonl.zst')):
            continue
        if path.suffix == '.zst':
            first = read_rollout(path).split(b'\n', 1)[0]
        else:
            with path.open('rb') as stream:
                first = stream.readline()
        if not first:
            continue
        meta = json.loads(first)
        if meta.get('type') != 'session_meta':
            continue
        payload = meta['payload']
        tid = payload['id']
        rollouts.setdefault(tid, []).append(path)
        if in_project(payload.get('cwd')):
            selected.add(tid)
edges = list(state.execute('SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges'))
while True:
    children = {child for parent, child in edges if parent in selected}
    if children <= selected:
        break
    selected |= children
if not selected:
    raise RuntimeError('No matching project conversations; no successful backup was created.')
selected_rows = [row for row in rows if row['id'] in selected]
for row in selected_rows:
    path = Path(row['rollout_path'])
    if path.is_file() and path not in rollouts.setdefault(row['id'], []):
        rollouts[row['id']].append(path)
missing = sorted(tid for tid in selected if not rollouts.get(tid))
if missing:
    raise RuntimeError(f'Missing source rollout files: {missing}')

# Capture each SQLite database with its backup API, including committed WAL data.
# Copy rollouts afterwards so these database offsets are covered by the raw files.
history = snapshot('thread_history_1.sqlite')
project_ids = {row['project_id'] for row in selected_rows if row.get('project_id')}
section_ids = {row['thread_section_id'] for row in selected_rows if row.get('thread_section_id')}
database_counts = {}
for name, db in [('state_5.sqlite', state), ('thread_history_1.sqlite', history)]:
    db.execute('PRAGMA foreign_keys=OFF')
    db.execute('PRAGMA secure_delete=ON')
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    for table in tables:
        if table.startswith('sqlite_') or table == '_sqlx_migrations':
            continue
        columns = {r[1] for r in db.execute('PRAGMA table_info(' + quote(table) + ')')}
        if table == 'threads':
            column, ids = 'id', selected
        elif table == 'thread_spawn_edges':
            placeholders = ','.join('?' for _ in selected)
            db.execute(f'DELETE FROM {quote(table)} WHERE parent_thread_id NOT IN ({placeholders}) OR child_thread_id NOT IN ({placeholders})', tuple(selected) * 2)
            continue
        elif 'thread_id' in columns:
            column, ids = 'thread_id', selected
        elif table == 'session_model_ids':
            column, ids = 'session_id', selected
        elif table == 'projects':
            column, ids = 'id', project_ids
        elif table in ('project_roots', 'project_idempotency_keys'):
            column, ids = 'project_id', project_ids
        elif table == 'thread_sections':
            column, ids = 'id', section_ids
        else:
            db.execute('DELETE FROM ' + quote(table))
            continue
        if ids:
            placeholders = ','.join('?' for _ in ids)
            db.execute(f'DELETE FROM {quote(table)} WHERE {quote(column)} NOT IN ({placeholders}) OR {quote(column)} IS NULL', tuple(ids))
        else:
            db.execute('DELETE FROM ' + quote(table))
    db.commit()
    db.execute('VACUUM')
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    assert not list(db.execute('PRAGMA foreign_key_check'))
    database_counts[name] = {table: db.execute('SELECT count(*) FROM ' + quote(table)).fetchone()[0] for table in tables if not table.startswith('sqlite_')}
    with sqlite3.connect(destination / 'codex' / name) as output:
        db.backup(output)
        assert output.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    output.close()

copied = []
user_attachment_texts = []
for tid in sorted(selected):
    for path in rollouts[tid]:
        relative = path.relative_to(source)
        if path.suffix == '.zst':
            relative = relative.with_suffix('')
        data = read_rollout(path)
        # Active sessions may append a partial last JSON line; capture full records.
        end = data.rfind(b'\n') + 1
        discarded = len(data) - end
        data = data[:end]
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
        assert records and records[0]['payload']['id'] == tid
        output = destination / 'codex' / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        assert hashlib.sha256(output.read_bytes()).hexdigest() == digest
        assert hashlib.sha256(read_rollout(path)[:len(data)]).hexdigest() == digest, f'Source prefix changed: {path}'
        copied.append({'thread_id': tid, 'path': str(relative), 'source_path': str(path.relative_to(source)), 'source_compressed': path.suffix == '.zst', 'bytes': len(data), 'records': len(records), 'sha256': digest, 'incomplete_tail_bytes_omitted': discarded})
        for record in records:
            payload = record.get('payload', {})
            if (record.get('type') == 'response_item' and payload.get('type') == 'message' and payload.get('role') == 'user') or (record.get('type') == 'event_msg' and payload.get('type') == 'user_message'):
                user_attachment_texts.append(json.dumps(payload, ensure_ascii=False).encode())

index_path = source / 'session_index.jsonl'
index_entries = []
if index_path.is_file():
    index_data = index_path.read_bytes()
    for line in index_data[:index_data.rfind(b'\n') + 1].splitlines():
        entry = json.loads(line)
        if entry.get('id') in selected:
            index_entries.append(entry)
(destination / 'codex' / 'session_index.jsonl').write_text(''.join(json.dumps(entry, ensure_ascii=False) + '\n' for entry in index_entries))

# Select attachments from user messages, excluding unrelated tool search results.
attachment_ids = set()
attachment_pattern = re.escape(str(source / 'attachments').encode()) + rb'/([A-Za-z0-9_-]+)/'
for data in user_attachment_texts:
    attachment_ids.update(re.findall(attachment_pattern, data))
for row in history.execute("SELECT item_json FROM thread_items WHERE item_type='userMessage'"):
    attachment_ids.update(re.findall(attachment_pattern, row[0].encode()))
attachment_files = []
for attachment_id in sorted(attachment_ids):
    folder = source / 'attachments' / attachment_id.decode()
    if not folder.is_dir():
        raise RuntimeError(f'Referenced attachment directory is missing: {folder}')
    for path in folder.rglob('*'):
        if path.is_file():
            relative = path.relative_to(source)
            output = destination / 'codex' / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(path.read_bytes())
            attachment_files.append(str(relative))

write_json(destination / 'threads.json', selected_rows)
user_rows = [row for row in selected_rows if row.get('thread_source') == 'user' or row['source'] in ('vscode', 'cli')]
manifest = {
    'format_version': 1,
    'started_at_utc': started.isoformat(),
    'completed_at_utc': datetime.now(timezone.utc).isoformat(),
    'client_timezone': 'America/Los_Angeles',
    'started_at_client_time': started.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),
    'source_codex_home': str(source),
    'workspace': str(workspace),
    'thread_count': len(selected),
    'user_thread_count': len(user_rows),
    'active_user_thread_count': sum(not row['archived'] for row in user_rows),
    'archived_user_thread_count': sum(bool(row['archived']) for row in user_rows),
    'related_thread_count': len(selected) - len(user_rows),
    'rollouts': copied,
    'attachment_files': attachment_files,
    'database_row_counts': database_counts,
    'notes': ['Point-in-time snapshot; running conversations can continue appending after capture.', 'Each SQLite database is consistent individually; databases and rollouts are captured sequentially.', 'Credentials, global configuration, logs, and unrelated projects are excluded.', 'No live source files were modified.', 'Zstandard-compressed rollouts are losslessly decompressed to JSONL in the backup.'],
}
write_json(destination / 'manifest.json', manifest)
lines = ['MCVLA Codex 聊天记录备份', '', '原始位置: ' + str(source), '项目位置: ' + str(workspace), '', f'已保存 {len(user_rows)} 个主聊天（{manifest["active_user_thread_count"]} 个未归档，{manifest["archived_user_thread_count"]} 个已归档）和 {manifest["related_thread_count"]} 个关联会话。', '', '主聊天索引:']
for row in user_rows:
    title = row.get('name') or next((entry.get('thread_name') for entry in reversed(index_entries) if entry['id'] == row['id']), None) or row['title'] or '(未命名)'
    lines.append(f'- {row["id"]}: {title.replace(chr(10), " ")}')
lines += ['', '内容:', '- codex/sessions 和 codex/archived_sessions: 原始 JSONL 会话记录。', '- codex/state_5.sqlite: 仅本项目的会话元数据；codex/thread_history_1.sqlite: 仅本项目的历史记录。', '- codex/session_index.jsonl、threads.json、manifest.json: 标题、会话清单、备份范围与时间。', '- SHA256SUMS: 所有备份文件的完整性校验值。', '', '这是一次快照；备份完成后新产生的消息需要重新运行上一层的 backup.py 保存。', '重新备份: python3 ' + str(backup_root / 'backup.py'), '校验: 在此备份目录运行 sha256sum -c SHA256SUMS', '', '恢复说明:', '原始 JSONL 可直接读取；数据库可用 SQLite 打开，不依赖原来的 home 目录。', '若需要在 Codex 内恢复，请先停止 Codex 服务并另存当前数据，再针对实际版本导入这些会话。', '此包是项目级备份，不要直接覆盖包含其他项目会话的现有数据库。', '数据库中的 rollout_path 保留原路径；恢复到其他 CODEX_HOME 时需要相应调整。', '未在运行中的 Codex 上执行恢复，已检查原始记录、数据库和文件校验值。', '本次没有修改源目录或配置自动定时备份。', '本备份位于工作区所在存储；它不能替代对该存储本身的异地备份。', '']
(destination / 'README.txt').write_text('\n'.join(lines))
checksums = []
for path in sorted(destination.rglob('*')):
    if path.is_file():
        checksums.append(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + str(path.relative_to(destination)))
(destination / 'SHA256SUMS').write_text('\n'.join(checksums) + '\n')
for path in destination.rglob('*'):
    if path.is_file():
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
state.close()
history.close()
final = destination.with_name(destination.name.removesuffix('.incomplete'))
destination.rename(final)
(backup_root / 'LATEST.txt').write_text(final.name + '\n')
print(json.dumps({'backup': str(final), 'threads': len(selected), 'user_chats': len(user_rows), 'active_user_chats': manifest['active_user_thread_count'], 'archived_user_chats': manifest['archived_user_thread_count'], 'rollout_files': len(copied), 'attachment_files': len(attachment_files), 'total_bytes': sum(p.stat().st_size for p in final.rglob('*') if p.is_file())}, ensure_ascii=False, indent=2))

"""Summarize native node-tool spans; no phone I/O and no inferred missing timings."""


def union_ms(spans):
    intervals = sorted((s['start_monotonic_ns'],
                        s['start_monotonic_ns'] + s['duration_ms'] * 1e6) for s in spans)
    total = 0
    end = None
    for lo, hi in intervals:
        total += max(0, hi - max(lo, end if end is not None else lo))
        end = max(hi, end if end is not None else hi)
    return total / 1e6


def summarize_node_timing(timing, call_id):
    out = dict(timing)
    spans = [s for s in timing.get('spans', []) if s.get('call_id') == call_id]
    roots = [s for s in spans if s.get('phase') in {'tool.tap', 'tool.scroll'}]
    if timing.get('error') or len(roots) != 1 or any(s.get('dropped_records', 0) for s in spans):
        out['status'] = 'incomplete'
        return out
    root = roots[0]
    spans = [s for s in spans if s.get('trace_id') == root['trace_id']]
    actions = [s for s in spans if s['phase'].startswith('action.')]
    trees = [s for s in spans if s['phase'] == 'screen.tree']
    first = min((s['start_monotonic_ns'] for s in actions), default=float('inf'))
    last = max((s['start_monotonic_ns'] + s['duration_ms'] * 1e6 for s in actions), default=float('inf'))
    pre = [s for s in trees if s['start_monotonic_ns'] + s['duration_ms'] * 1e6 <= first]
    post = [s for s in trees if s['start_monotonic_ns'] >= last]
    during = [s for s in trees if s not in pre and s not in post]
    groups = {
        'pre_tree': pre, 'post_tree': post, 'during_action_tree': during,
        'action': actions,
        'page_wait': [s for s in spans if s['phase'] == 'wait.page_settle'],
        'pause': [s for s in spans if s['phase'] == 'wait.pause'],
        'verification_image': [s for s in spans if s['phase'] == 'screen.image_total'],
    }
    out.update(status='complete', call_id=call_id, trace_id=root['trace_id'],
               native_tool_ms=root['duration_ms'], action_attempted=bool(actions),
               tree_count=len(trees), tree_total_ms=union_ms(trees),
               tree_max_ms=max((s['duration_ms'] for s in trees), default=0),
               tree_reads=[dict(phase=('before_action' if s in pre else 'after_action' if s in post else 'during_action'),
                                duration_ms=s['duration_ms'], error_type=s.get('error_type'))
                           for s in sorted(trees, key=lambda s: s['start_monotonic_ns'])])
    for name, items in groups.items():
        out[name + '_ms'] = union_ms(items)
        out[name + '_count'] = len(items)
    # Union avoids double-counting nested action.click -> action.tap spans.
    covered = union_ms([s for items in groups.values() for s in items])
    out['other_native_ms'] = max(0, root['duration_ms'] - covered)
    return out

import 'api.dart';
import 'phase2_assist.dart';

typedef Edit = Map<String, dynamic>;

/// All offsets refer to the unchanged input, including after undo or a deletion.
class ReviewSession {
  ReviewSession(this.input, List<dynamic> changes)
    : points = input.runes.toList() {
    for (final change in changes) {
      _add(change as Edit);
    }
    _sort();
    for (var i = 1; i < edits.length; i++) {
      if (editsOverlap(edits[i - 1], edits[i])) _hasAlternatives = true;
    }
  }

  final String input;
  final List<int> points;
  final edits = <Edit>[];
  final _ids = <String>{};
  final _decisions = <String, bool>{};
  final _history = <({Edit focus, Map<String, bool?> before})>[];
  int index = 0;
  bool showHints = true;
  bool _hasAlternatives = false;

  Edit? get current => edits.isEmpty ? null : edits[index];
  int get remaining => edits.length - _decisions.length;
  bool get canUndo => _history.isNotEmpty;
  bool? decision(Edit edit) => _decisions[edit['id']];
  Set<String> get applied => {
    for (final entry in _decisions.entries)
      if (entry.value) entry.key,
  };
  String get output => applyEdits(input, edits, applied);
  Iterable<Edit> get needsReview => edits.where(
    (edit) => decision(edit) == true && edit['accepted'] == false,
  );

  /// Đề xuất máy chủ đánh dấu "cần xem lại" (accepted != true) mà người dùng chưa quyết định.
  /// "Áp dụng tất cả" không bao giờ áp dụng chúng; người dùng phải duyệt từng cái.
  Iterable<Edit> get pendingReview =>
      edits.where((edit) => decision(edit) == null && edit['accepted'] != true);

  /// Phép sửa chắc chắn còn chờ: đây là những gì "Áp dụng tất cả" sẽ áp dụng.
  Iterable<Edit> get pendingConfident =>
      edits.where((edit) => decision(edit) == null && edit['accepted'] == true);

  void _add(Edit edit) {
    final start = edit['start'] as int, end = edit['end'] as int;
    if (start < 0 ||
        end < start ||
        end > points.length ||
        String.fromCharCodes(points, start, end) != edit['source'] ||
        !_ids.add(edit['id'] as String)) {
      throw const FormatException(
        'Đề xuất không khớp văn bản. Hãy kiểm tra lại.',
      );
    }
    edits.add(edit);
  }

  void _sort() {
    edits.sort((a, b) {
      final order = (a['start'] as int).compareTo(b['start'] as int);
      return order != 0 ? order : (a['end'] as int).compareTo(b['end'] as int);
    });
  }

  int addContext(List<dynamic> suggestions) {
    final before = edits.length;
    final selection = applied;
    for (final edit in suggestions) {
      if (!_ids.contains(edit['id']) &&
          canAppendContextEdit(edit, edits, selection)) {
        _add(edit as Edit);
      }
    }
    if (before == edits.length) return 0;
    _hasAlternatives = true;
    final first = edits[before];
    _sort();
    index = edits.indexOf(first);
    return edits.length - before;
  }

  // Phase 2 can suggest a whole phrase as an alternative to individual words.
  // Only one version of the same stretch of text can appear inline.
  Iterable<Edit> get visible {
    if (!_hasAlternatives) return edits;
    final selected = <Edit>[current!];
    // The focused alternative takes precedence, then confirmed changes.
    for (final edit in [
      ...edits.where((e) => decision(e) == true),
      ...edits.where((e) => decision(e) == null && isContextEdit(e)),
      ...edits.where((e) => !isContextEdit(e)),
    ]) {
      if (!selected.any((other) => editsOverlap(edit, other))) {
        selected.add(edit);
      }
    }
    final ids = selected.map((e) => e['id']).toSet();
    return edits.where((e) => ids.contains(e['id']));
  }

  void choose(bool accept) {
    final focus = current!;
    final before = <String, bool?>{};
    void set(Edit edit, bool value) {
      final id = edit['id'] as String;
      before[id] = _decisions[id];
      _decisions[id] = value;
    }

    if (accept && _hasAlternatives) {
      for (final other in edits) {
        if (other != focus && editsOverlap(other, focus)) set(other, false);
      }
    }
    set(focus, accept);
    _history.add((focus: focus, before: before));
    if (remaining > 0) {
      do {
        index = (index + 1) % edits.length;
      } while (decision(current!) != null);
    }
  }

  /// One history entry for all pending confident edits. Never replace an earlier
  /// decision, even if a later context suggestion covers the same words.
  /// Suggestions that need review stay pending; returns how many were applied.
  int applyAll() {
    final pending = pendingConfident.toList();
    if (pending.isEmpty) return 0;
    final focus = current!;
    final before = <String, bool?>{
      for (final edit in pending) edit['id'] as String: null,
    };

    var count = 0;
    if (!_hasAlternatives) {
      for (final id in before.keys) {
        _decisions[id] = true;
      }
      count = before.length;
    } else {
      // Prefer the highlighted option, then the backend's order.
      final chosen = edits.where((edit) => decision(edit) == true).toList();
      for (final edit in [
        if (pending.contains(focus)) focus,
        ...pending.where((e) => e != focus),
      ]) {
        final apply = !chosen.any((other) => editsOverlap(edit, other));
        _decisions[edit['id'] as String] = apply;
        if (apply) {
          chosen.add(edit);
          count++;
        }
      }
    }
    _history.add((focus: focus, before: before));
    // Đưa con trỏ tới đề xuất cần xem lại đầu tiên (nếu còn).
    final next = pendingReview.firstOrNull;
    if (next != null) index = edits.indexOf(next);
    return count;
  }

  void undo() {
    final last = _history.removeLast();
    for (final entry in last.before.entries) {
      if (entry.value == null) {
        _decisions.remove(entry.key);
      } else {
        _decisions[entry.key] = entry.value!;
      }
    }
    index = edits.indexOf(last.focus);
  }
}

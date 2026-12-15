import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';

import 'review_session.dart';

const _ink = Color(0xff153e32);
const _green = Color(0xff165b44);
const _hint = Color(0xff13764d);
const _pale = Color(0xffeff5f0);
const _body = TextStyle(
  fontSize: 17,
  height: 1.84,
  color: Color(0xff1e342c),
  letterSpacing: -.12,
);

enum _Tab { original, review, preview }

class ReviewScreen extends StatefulWidget {
  const ReviewScreen({
    super.key,
    required this.session,
    required this.onShare,
    this.learning = false,
  });
  final ReviewSession session;
  final ValueChanged<String> onShare;
  final bool learning;

  @override
  State<ReviewScreen> createState() => _ReviewScreenState();
}

class _ReviewScreenState extends State<ReviewScreen> {
  ReviewSession get session => widget.session;
  _Tab tab = _Tab.review;
  final scroll = ScrollController();
  final paragraph = GlobalKey();
  final taps = <Edit, TapGestureRecognizer>{};
  TextSelection? target;

  @override
  void initState() {
    super.initState();
    if (session.current == null) {
      tab = _Tab.preview;
    } else {
      reveal(animate: false);
    }
  }

  @override
  void dispose() {
    for (final tap in taps.values) {
      tap.dispose();
    }
    scroll.dispose();
    super.dispose();
  }

  // RenderParagraph measures the actual wrapped lines, including optional hints.
  // Its TextSelection offsets use UTF-16, not the API's Unicode code points.
  void reveal({bool animate = true}) {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted ||
          tab != _Tab.review ||
          !scroll.hasClients ||
          target == null) {
        return;
      }
      final render =
          paragraph.currentContext?.findRenderObject() as RenderParagraph?;
      final boxes = render?.getBoxesForSelection(target!);
      if (boxes == null || boxes.isEmpty) return;
      final position = scroll.position;
      final y = boxes.first.toRect().center.dy;
      final destination = (y - position.viewportDimension / 2)
          .clamp(0.0, position.maxScrollExtent)
          .toDouble();
      if (animate && !MediaQuery.disableAnimationsOf(context)) {
        scroll.animateTo(
          destination,
          duration: const Duration(milliseconds: 230),
          curve: Curves.easeOutCubic,
        );
      } else {
        scroll.jumpTo(destination);
      }
    });
  }

  void showTab(_Tab next) {
    setState(() => tab = next);
    if (next == _Tab.review) reveal(animate: false);
  }

  void focus(int index) {
    setState(() => session.index = index % session.edits.length);
    reveal();
  }

  void choose(bool accept) {
    setState(() {
      session.choose(accept);
      if (session.remaining == 0) tab = _Tab.preview;
    });
    if (tab == _Tab.review) reveal();
  }

  /// Chỉ áp dụng phép sửa chắc chắn; đề xuất cần xem lại vẫn chờ người dùng duyệt từng cái.
  void applyAll() {
    setState(() {
      session.applyAll();
      tab = _Tab.preview;
    });
  }

  void undo() {
    setState(() {
      session.undo();
      tab = _Tab.review;
    });
    reveal();
  }

  Widget annotatedText() {
    final spans = <InlineSpan>[];
    final pending = <TextSelection>[];
    var cursor = 0, offset = 0;
    target = null;

    void append(String text, {TextStyle? style, TapGestureRecognizer? tap}) {
      if (text.isEmpty) return;
      spans.add(TextSpan(text: text, style: style, recognizer: tap));
      offset += text.length;
    }

    for (final edit in session.visible) {
      final start = edit['start'] as int, end = edit['end'] as int;
      append(String.fromCharCodes(session.points, cursor, start));
      final tap = taps.putIfAbsent(
        edit,
        () =>
            TapGestureRecognizer()
              ..onTap = () => focus(session.edits.indexOf(edit)),
      );
      final applied = session.decision(edit);
      final active = edit == session.current;
      final source = edit['source'] as String;
      final replacement = edit['replacement'] as String;
      final word = applied == true ? replacement : source;
      final begin = offset;
      final mark = word.isEmpty
          ? (applied == true ? '✓' : '＋')
          : word.trimRight();
      append(
        mark,
        tap: tap,
        style: applied == true ? const TextStyle(color: _hint) : null,
      );
      final range = TextSelection(baseOffset: begin, extentOffset: offset);
      if (active) target = range;
      if (applied == null) pending.add(range);
      if (session.showHints && applied == null) {
        final hint = replacement.isEmpty ? 'xóa' : replacement.trim();
        append(
          '\u00a0($hint)',
          tap: tap,
          style: const TextStyle(
            color: _hint,
            fontSize: 15,
            fontWeight: FontWeight.w600,
          ),
        );
      }
      append(word.substring(word.trimRight().length));
      cursor = end;
    }
    append(String.fromCharCodes(session.points, cursor));
    return SingleChildScrollView(
      controller: scroll,
      child: CustomPaint(
        painter: _Marks(paragraph, pending, target),
        child: RichText(
          key: paragraph,
          textScaler: MediaQuery.textScalerOf(context),
          text: TextSpan(
            style: Theme.of(context).textTheme.bodyMedium!.merge(_body),
            children: spans,
          ),
        ),
      ),
    );
  }

  Widget header(bool compact) => Padding(
    padding: EdgeInsets.fromLTRB(18, compact ? 0 : 8, 18, compact ? 5 : 14),
    child: Column(
      children: [
        Row(
          children: [
            IconButton.filled(
              tooltip: 'Quay lại soạn thảo',
              style: IconButton.styleFrom(
                backgroundColor: _green,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(11),
                ),
              ),
              onPressed: () => Navigator.pop(context),
              icon: const Icon(Icons.arrow_back_rounded, size: 22),
            ),
            const SizedBox(width: 8),
            const Expanded(
              child: FittedBox(
                alignment: Alignment.centerLeft,
                fit: BoxFit.scaleDown,
                child: Text(
                  'GrammarCheck',
                  style: TextStyle(
                    fontSize: 21,
                    fontWeight: FontWeight.w800,
                    letterSpacing: -.8,
                    color: _ink,
                  ),
                ),
              ),
            ),
            const SizedBox(width: 6),
            DecoratedBox(
              decoration: BoxDecoration(
                color: const Color(0xffdcece3),
                borderRadius: BorderRadius.circular(30),
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 11,
                  vertical: 6,
                ),
                child: Text(
                  session.remaining == 0 && session.edits.isNotEmpty
                      ? 'Đã duyệt'
                      : '${session.remaining} gợi ý',
                  style: const TextStyle(
                    color: _green,
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ),
          ],
        ),
        if (!compact) const SizedBox(height: 12),
        DecoratedBox(
          decoration: BoxDecoration(
            color: const Color(0xffe2e9e3),
            borderRadius: BorderRadius.circular(13),
          ),
          child: Padding(
            padding: const EdgeInsets.all(4),
            child: Row(
              children: [
                for (final item in _Tab.values)
                  Expanded(
                    child: Semantics(
                      selected: item == tab,
                      button: true,
                      child: Material(
                        color: item == tab ? Colors.white : Colors.transparent,
                        borderRadius: BorderRadius.circular(10),
                        child: InkWell(
                          borderRadius: BorderRadius.circular(10),
                          onTap: () => showTab(item),
                          child: Padding(
                            padding: EdgeInsets.symmetric(
                              vertical: compact ? 6 : 10,
                              horizontal: 4,
                            ),
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              child: Text(
                                [
                                  'Bản gốc',
                                  'Xem lỗi',
                                  'Bản đã sửa',
                                ][item.index],
                                style: const TextStyle(
                                  fontWeight: FontWeight.w600,
                                  color: _ink,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
      ],
    ),
  );

  Widget document(bool compact) => Container(
    margin: EdgeInsets.fromLTRB(14, 0, 14, compact ? 4 : 12),
    padding: const EdgeInsets.symmetric(horizontal: 18),
    decoration: BoxDecoration(
      color: Colors.white,
      borderRadius: BorderRadius.circular(20),
    ),
    child: Column(
      children: [
        if (tab == _Tab.review && session.current != null) ...[
          Row(
            children: [
              const Expanded(
                child: Text(
                  'Hiện gợi ý trong ngoặc',
                  style: TextStyle(
                    color: Color(0xff36544a),
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              Switch.adaptive(
                value: session.showHints,
                activeTrackColor: const Color(0xff227957),
                onChanged: (value) {
                  setState(() => session.showHints = value);
                  reveal(animate: false);
                },
              ),
            ],
          ),
          const Divider(height: 1, color: Color(0xffe8ede9)),
        ],
        Expanded(
          child: Padding(
            padding: EdgeInsets.symmetric(vertical: compact ? 4 : 14),
            child: SizedBox(
              width: double.infinity,
              child: tab == _Tab.review
                  ? annotatedText()
                  : SingleChildScrollView(
                      key: ValueKey(tab),
                      child: SelectableText(
                        tab == _Tab.original ? session.input : session.output,
                        style: _body,
                      ),
                    ),
            ),
          ),
        ),
      ],
    ),
  );

  Widget get undoButton => TextButton(
    onPressed: session.canUndo ? undo : null,
    style: TextButton.styleFrom(
      foregroundColor: _green,
      padding: const EdgeInsets.symmetric(horizontal: 4),
    ),
    child: const FittedBox(fit: BoxFit.scaleDown, child: Text('Hoàn tác')),
  );

  Widget action(
    String title,
    VoidCallback? onTap, {
    bool primary = false,
    int flex = 1,
    Color background = _pale,
  }) => Expanded(
    flex: flex,
    child: FilledButton(
      onPressed: onTap,
      style: FilledButton.styleFrom(
        foregroundColor: primary ? Colors.white : _ink,
        backgroundColor: primary ? _green : background,
        minimumSize: const Size(0, 46),
        padding: const EdgeInsets.symmetric(horizontal: 8),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      ),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Text(
          title,
          style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
        ),
      ),
    ),
  );

  Widget arrow(int direction) => IconButton.filled(
    tooltip: direction < 0 ? 'Đề xuất trước' : 'Đề xuất sau',
    style: IconButton.styleFrom(backgroundColor: _pale, foregroundColor: _ink),
    onPressed: session.edits.length > 1
        ? () => focus(session.index + direction)
        : null,
    icon: Icon(
      direction < 0 ? Icons.arrow_upward : Icons.arrow_downward,
      size: 21,
    ),
  );

  Widget suggestion(Edit edit, double maxDetails) {
    final multiple = session.edits.length > 1;
    final kind = switch (edit['kind']) {
      'casing' => 'Viết hoa',
      'punctuation' => 'Dấu câu',
      'abbreviation' => 'Viết tắt',
      'grammar' => 'Ngữ pháp',
      'spacing' => 'Khoảng trắng',
      'insertion' => 'Thêm từ',
      'deletion' => 'Xóa từ',
      'rewrite' => 'Diễn đạt',
      _ => 'Chính tả',
    };
    final from = (edit['source'] as String).trim();
    final to = (edit['replacement'] as String).trim();
    final decision = session.decision(edit);
    final reason = [
      if (decision != null) decision ? 'Đã áp dụng.' : 'Đã bỏ qua.',
      edit['explanation'],
      edit['reason'],
    ].whereType<String>().where((s) => s.isNotEmpty).join(' ');
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          children: [
            Expanded(
              child: FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerLeft,
                child: Text(
                  'Đề xuất ${session.index + 1}/${session.edits.length}  ·  $kind',
                  style: const TextStyle(
                    fontSize: 14,
                    fontWeight: FontWeight.w600,
                    color: Color(0xff37594b),
                  ),
                ),
              ),
            ),
            if (multiple)
              IconButton(
                tooltip: 'Hoàn tác',
                onPressed: session.canUndo ? undo : null,
                color: _green,
                icon: const Icon(Icons.undo_rounded),
              ),
            arrow(-1),
            arrow(1),
          ],
        ),
        ConstrainedBox(
          constraints: BoxConstraints(maxHeight: maxDetails),
          child: SingleChildScrollView(
            key: ValueKey(edit['id']),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text.rich(
                  TextSpan(
                    children: [
                      if (from.isNotEmpty)
                        TextSpan(
                          text: from,
                          style: const TextStyle(
                            color: Color(0xffbb3540),
                            decoration: TextDecoration.lineThrough,
                            decorationColor: Color(0xffbb3540),
                          ),
                        ),
                      TextSpan(
                        text: from.isEmpty ? '+ ' : '  →  ',
                        style: const TextStyle(color: Color(0xff819289)),
                      ),
                      TextSpan(
                        text: to.isEmpty ? 'Xóa' : to,
                        style: const TextStyle(color: _hint),
                      ),
                    ],
                  ),
                  style: const TextStyle(
                    fontSize: 21,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  reason,
                  style: const TextStyle(
                    fontSize: 15,
                    height: 1.4,
                    color: Color(0xff53665d),
                  ),
                ),
                if (widget.learning && edit['lesson_id'] != null)
                  TextButton(
                    onPressed: () => Navigator.pop(context, true),
                    child: const Text('Khám phá bài học liên quan'),
                  ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 10),
        Row(
          children: [
            if (!multiple) ...[undoButton, const SizedBox(width: 8)],
            action(
              'Bỏ qua',
              decision == false ? null : () => choose(false),
              flex: 3,
            ),
            const SizedBox(width: 8),
            action(
              'Áp dụng',
              decision == true ? null : () => choose(true),
              primary: !multiple,
              background: const Color(0xffdceee4),
              flex: multiple ? 4 : 3,
            ),
            if (multiple) ...[
              const SizedBox(width: 8),
              action(
                'Áp dụng tất cả',
                session.pendingConfident.isEmpty ? null : applyAll,
                primary: true,
                flex: 5,
              ),
            ],
          ],
        ),
      ],
    );
  }

  Widget summary() {
    final empty = session.edits.isEmpty;
    final original = tab == _Tab.original;
    final text = original ? session.input : session.output;
    // Đề xuất cần xem lại người dùng đã tự áp dụng, và những cái "Áp dụng tất cả" đã bỏ qua.
    final flagged = original ? <Edit>[] : session.needsReview.toList();
    final skipped = original ? <Edit>[] : session.pendingReview.toList();
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                empty
                    ? 'Không có đề xuất sửa.'
                    : original
                    ? 'Văn bản gốc'
                    : 'Đã áp dụng ${session.applied.length}/${session.edits.length} đề xuất',
                style: const TextStyle(
                  color: _ink,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            IconButton(
              tooltip: 'Sao chép',
              onPressed: () async {
                await Clipboard.setData(ClipboardData(text: text));
                if (mounted) {
                  ScaffoldMessenger.of(
                    context,
                  ).showSnackBar(const SnackBar(content: Text('Đã sao chép.')));
                }
              },
              icon: const Icon(Icons.copy_outlined),
            ),
            IconButton(
              tooltip: original ? 'Chia sẻ bản gốc' : 'Chia sẻ bản sửa',
              onPressed: () => widget.onShare(text),
              icon: const Icon(Icons.ios_share),
            ),
          ],
        ),
        if (skipped.isNotEmpty)
          Align(
            alignment: Alignment.centerLeft,
            child: TextButton.icon(
              onPressed: () {
                session.index = session.edits.indexOf(skipped.first);
                showTab(_Tab.review);
              },
              icon: const Icon(Icons.rule, size: 18),
              label: Text(
                'Đã bỏ qua ${skipped.length} đề xuất cần xem lại - chạm để duyệt',
              ),
              style: TextButton.styleFrom(
                foregroundColor: const Color(0xff88500a),
              ),
            ),
          ),
        if (flagged.isNotEmpty)
          Align(
            alignment: Alignment.centerLeft,
            child: TextButton.icon(
              onPressed: () {
                session.index = session.edits.indexOf(flagged.first);
                showTab(_Tab.review);
              },
              icon: const Icon(Icons.info_outline, size: 18),
              label: Text('${flagged.length} đề xuất cần xem lại'),
              style: TextButton.styleFrom(
                foregroundColor: const Color(0xff88500a),
              ),
            ),
          ),
        Row(
          children: [
            if (!empty) undoButton,
            action(
              empty ? 'Quay lại soạn thảo' : 'Quay lại duyệt',
              empty ? () => Navigator.pop(context) : () => showTab(_Tab.review),
              primary: true,
            ),
          ],
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: const Color(0xfff1f5f1),
    body: SafeArea(
      bottom: false,
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 760),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final height =
                  constraints.maxHeight - MediaQuery.paddingOf(context).bottom;
              final compact = height < 580;
              final edit = session.current;
              return Column(
                children: [
                  header(compact),
                  Expanded(child: document(compact)),
                  DecoratedBox(
                    decoration: const BoxDecoration(
                      color: Colors.white,
                      borderRadius: BorderRadius.vertical(
                        top: Radius.circular(24),
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: Color(0x0d1a3523),
                          blurRadius: 18,
                          offset: Offset(0, -3),
                        ),
                      ],
                    ),
                    child: SafeArea(
                      top: false,
                      child: Padding(
                        padding: EdgeInsets.fromLTRB(
                          20,
                          compact ? 0 : 8,
                          20,
                          compact ? 0 : 12,
                        ),
                        child: tab == _Tab.review && edit != null
                            ? suggestion(edit, height * (compact ? .15 : .22))
                            : summary(),
                      ),
                    ),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    ),
  );
}

// Paint under the glyphs instead of on the baseline, keeping dấu nặng visible.
// Use the laid-out boxes so a wrapped phrase has one wave per line.
class _Marks extends CustomPainter {
  _Marks(this.key, this.pending, this.active);
  final GlobalKey key;
  final List<TextSelection> pending;
  final TextSelection? active;

  @override
  void paint(Canvas canvas, Size size) {
    final text = key.currentContext!.findRenderObject()! as RenderParagraph;
    if (active != null) {
      final yellow = Paint()..color = const Color(0xffffedb3);
      for (final box in text.getBoxesForSelection(active!)) {
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            box.toRect().inflate(1),
            const Radius.circular(5),
          ),
          yellow,
        );
      }
    }
    final red = Paint()
      ..color = const Color(0xffe33943)
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeWidth = 1.8;
    final waves = Path();
    for (final range in pending) {
      for (final box in text.getBoxesForSelection(range)) {
        final y = box.bottom + 2;
        waves.moveTo(box.left, y);
        var rise = 3.0;
        for (var x = box.left; x < box.right; x += 5) {
          final end = (x + 5).clamp(x, box.right);
          waves.quadraticBezierTo((x + end) / 2, y + rise, end, y);
          rise = -rise;
        }
      }
    }
    canvas.drawPath(waves, red);
  }

  @override
  bool shouldRepaint(_Marks oldDelegate) => true;
}

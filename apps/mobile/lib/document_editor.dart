import 'package:flutter/material.dart';

const editorGreen = Color(0xff165b44);
const editorBackground = Color(0xfff1f5f1);
const documentLimit = 30000;

class DocumentEditor extends StatefulWidget {
  const DocumentEditor({
    super.key,
    required this.controller,
    required this.busy,
    required this.onPaste,
    required this.onOpen,
    required this.onClear,
    required this.onChanged,
  });

  final TextEditingController controller;
  final bool busy;
  final VoidCallback onPaste, onOpen, onClear, onChanged;

  @override
  State<DocumentEditor> createState() => _DocumentEditorState();
}

class _DocumentEditorState extends State<DocumentEditor> {
  final focus = FocusNode();
  final _wordPattern = RegExp(r'\S+');
  String _countedText = '';
  int _words = 0, _characters = 0;

  @override
  void dispose() {
    focus.dispose();
    super.dispose();
  }

  Widget tool(IconData icon, String label, VoidCallback action) =>
      TextButton.icon(
        onPressed: widget.busy ? null : action,
        style: TextButton.styleFrom(
          foregroundColor: editorGreen,
          textStyle: Theme.of(context).textTheme.labelLarge!.copyWith(
            fontSize: 14,
            fontWeight: FontWeight.w600,
          ),
          padding: const EdgeInsets.symmetric(horizontal: 10),
        ),
        icon: Icon(icon, size: 19),
        label: Text(label),
      );

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([focus, widget.controller]),
    child: TextField(
      controller: widget.controller,
      focusNode: focus,
      enabled: !widget.busy,
      maxLines: null,
      expands: true,
      maxLength: documentLimit,
      autocorrect: false,
      keyboardType: TextInputType.multiline,
      textAlignVertical: TextAlignVertical.top,
      onChanged: (_) => widget.onChanged(),
      onTapOutside: (_) => focus.unfocus(),
      style: const TextStyle(
        fontSize: 17,
        height: 1.65,
        color: Color(0xff203c32),
      ),
      decoration: const InputDecoration(
        isCollapsed: true,
        counterText: '',
        filled: false,
        border: InputBorder.none,
      ),
    ),
    builder: (context, field) {
      final text = widget.controller.text;
      final empty = text.isEmpty;
      // Cursor movements and focus changes also notify the controller.
      if (_countedText != text) {
        _countedText = text;
        _characters = text.runes.length;
        _words = _wordPattern.allMatches(text).length;
      }
      final quiet = empty && !focus.hasFocus;
      return DecoratedBox(
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(22),
          border: Border.all(
            color: focus.hasFocus
                ? const Color(0xff74ac95)
                : const Color(0xffe1eae3),
          ),
          boxShadow: const [
            BoxShadow(
              blurRadius: 18,
              offset: Offset(0, 5),
              color: Color(0x07163b2d),
            ),
          ],
        ),
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(10, 6, 10, 4),
              child: Row(
                children: [
                  Expanded(
                    child: FittedBox(
                      alignment: Alignment.centerLeft,
                      fit: BoxFit.scaleDown,
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          TextFieldTapRegion(
                            child: tool(
                              Icons.content_paste_rounded,
                              'Dán',
                              widget.onPaste,
                            ),
                          ),
                          const SizedBox(width: 4),
                          tool(
                            Icons.folder_open_rounded,
                            'Mở TXT',
                            widget.onOpen,
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(width: 4),
                  if (focus.hasFocus)
                    TextFieldTapRegion(
                      child: IconButton(
                        tooltip: 'Ẩn bàn phím',
                        onPressed: focus.unfocus,
                        color: editorGreen,
                        icon: const Icon(Icons.keyboard_hide_outlined),
                      ),
                    ),
                  IconButton(
                    tooltip: 'Xóa toàn bộ văn bản',
                    onPressed: empty || widget.busy ? null : widget.onClear,
                    color: const Color(0xffb6443e),
                    disabledColor: const Color(0xffa6b6ad),
                    icon: const Icon(Icons.delete_outline_rounded, size: 23),
                  ),
                ],
              ),
            ),
            const Divider(
              height: 1,
              indent: 18,
              endIndent: 18,
              color: Color(0xffe9eeea),
            ),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(19, 14, 19, 8),
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    Semantics(label: 'Văn bản', child: field),
                    if (quiet) const IgnorePointer(child: _EmptyDocument()),
                  ],
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(19, 6, 19, 15),
              child: DefaultTextStyle(
                style: Theme.of(context).textTheme.bodySmall!.copyWith(
                  color: const Color(0xff61766d),
                  fontSize: 13,
                ),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Flexible(
                      flex: 2,
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Text('$_words từ'),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Flexible(
                      flex: 3,
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Text(
                          '$_characters / 30.000',
                          style: _characters > documentLimit
                              ? const TextStyle(color: Colors.red)
                              : null,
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
    },
  );
}

class _EmptyDocument extends StatelessWidget {
  const _EmptyDocument();

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, constraints) => Center(
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (constraints.maxHeight > 150) ...[
              const CustomPaint(size: Size(124, 106), painter: _Paper()),
              const SizedBox(height: 16),
            ],
            const Text(
              'Nhập hoặc dán văn bản…',
              style: TextStyle(color: Color(0xff63796e), fontSize: 16),
            ),
          ],
        ),
      ),
    ),
  );
}

class _Paper extends CustomPainter {
  const _Paper();
  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..strokeCap = StrokeCap.round;
    void sheet(Color fill, Color edge) {
      final paper = RRect.fromRectAndRadius(
        const Rect.fromLTWH(32, 14, 59, 74),
        const Radius.circular(9),
      );
      canvas.drawRRect(
        paper,
        paint
          ..style = PaintingStyle.fill
          ..color = fill,
      );
      canvas.drawRRect(
        paper,
        paint
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6
          ..color = edge,
      );
    }

    canvas.drawCircle(
      const Offset(62, 53),
      51,
      paint..color = const Color(0xfff0f7f2),
    );
    canvas.save();
    canvas.translate(-13, 10);
    canvas.rotate(-.18);
    sheet(const Color(0xffd1ebdc), const Color(0xffb2d8c3));
    canvas.restore();
    canvas.save();
    canvas.translate(9, -3);
    canvas.rotate(.08);
    sheet(Colors.white, const Color(0xff83baa0));
    paint
      ..strokeWidth = 3
      ..color = const Color(0xffacd2bc);
    for (final y in [34.0, 44.0, 54.0, 64.0]) {
      canvas.drawLine(Offset(44, y), Offset(y == 64 ? 58 : 77, y), paint);
    }
    canvas.restore();
    canvas.drawCircle(
      const Offset(88, 75),
      20,
      paint
        ..style = PaintingStyle.fill
        ..color = Colors.white,
    );
    canvas.drawCircle(const Offset(88, 75), 17, paint..color = editorGreen);
    canvas.drawPath(
      Path()
        ..moveTo(81, 75)
        ..lineTo(86, 80)
        ..lineTo(95, 70),
      paint
        ..color = Colors.white
        ..style = PaintingStyle.stroke
        ..strokeJoin = StrokeJoin.round
        ..strokeWidth = 3,
    );
  }

  @override
  bool shouldRepaint(_Paper oldDelegate) => false;
}

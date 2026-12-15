import 'dart:convert';
import 'package:grammarcheck_mobile/main.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:grammarcheck_mobile/review.dart';
import 'package:grammarcheck_mobile/review_session.dart';

Edit change(String id, int start, String source, String replacement) => {
  'id': id,
  'start': start,
  'end': start + source.runes.length,
  'source': source,
  'replacement': replacement,
  'kind': 'spelling',
  'explanation': 'Kiểm tra chính tả.',
  'accepted': true,
};

Future<void> display(
  WidgetTester tester,
  ReviewSession session, {
  ValueChanged<String>? share,
  Size size = const Size(390, 844),
}) async {
  tester.view.devicePixelRatio = 1;
  tester.view.physicalSize = size;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(
    MaterialApp(
      home: ReviewScreen(session: session, onShare: share ?? (_) {}),
    ),
  );
  await tester.pumpAndSettle();
}

Finder document() => find.byWidgetPredicate(
  (w) => w is RichText && w.key is GlobalKey && w.text.style?.fontSize == 17,
);

void main() {
  test(
    'apply all preserves prior choices and undo restores just the batch',
    () {
      const input = '🙂 Toi đi đi hoc hoc';
      final session = ReviewSession(input, [
        change('end', input.runes.length, '', '.'),
        change('repeat', 6, 'đi ', ''),
        change('first', 12, 'hoc', 'học'),
        change('second', 16, 'hoc', 'học'),
        change('start', 2, 'Toi', 'Tôi'),
      ]);
      session.choose(true);
      session.index = 2;
      session.choose(false);
      final previousIndex = session.index;
      session.applyAll();
      expect(session.output, '🙂 Tôi đi hoc học.');
      expect(session.remaining, 0);
      session.applyAll();
      session.undo();
      expect(session.index, previousIndex);
      expect(session.output, '🙂 Tôi đi đi hoc hoc');
      expect(session.remaining, 3);
      expect(session.decision(session.edits[2]), isFalse);
      session.undo();
      expect(session.remaining, 4);
    },
  );

  test('bulk change resolves alternatives and preserves an applied word', () {
    final session = ReviewSession('trong tai bien', [
      change('one', 10, 'bien', 'biến'),
    ]);
    session.choose(true);
    session.addContext([
      change('phase2-phrase', 0, 'trong tai bien', 'trọng tài biên'),
    ]);
    session.applyAll();
    expect(session.output, 'trong tai biến');
    expect(session.remaining, 0);
    session.undo();
    session.undo();
    session.index = 0;
    session.applyAll();
    expect(session.output, 'trọng tài biên');
    expect(session.applied, {'phase2-phrase'});
  });

  testWidgets('one tap handles twelve edits, previews and undoes as a group', (
    tester,
  ) async {
    final session = ReviewSession('hoc ' * 12, [
      for (var i = 0; i < 12; i++) change('word-$i', i * 4, 'hoc', 'học'),
    ]);
    await display(tester, session, size: const Size(320, 568));
    await tester.tap(find.text('Áp dụng tất cả'));
    await tester.pumpAndSettle();
    expect(
      tester.widget<SelectableText>(find.byType(SelectableText)).data,
      'học ' * 12,
    );
    expect(find.text('Đã áp dụng 12/12 đề xuất'), findsOneWidget);
    await tester.tap(find.text('Hoàn tác'));
    await tester.pumpAndSettle();
    expect(session.output, session.input);
    expect(session.remaining, 12);
    expect(session.canUndo, isFalse);
  });

  testWidgets('preview links to flagged edit and disables completed batch', (
    tester,
  ) async {
    final session = ReviewSession('Toi nhéee', [
      change('one', 0, 'Toi', 'Tôi'),
      {...change('two', 4, 'nhéee', 'hoặc'), 'accepted': false},
    ]);
    await display(tester, session);
    await tester.tap(find.text('Áp dụng tất cả'));
    await tester.pumpAndSettle();
    expect(session.output, 'Tôi nhéee'); // đề xuất cần xem lại không bị áp dụng
    await tester.tap(
      find.text('Đã bỏ qua 1 đề xuất cần xem lại - chạm để duyệt'),
    );
    await tester.pumpAndSettle();
    expect(session.index, 1);
    final button = find.widgetWithText(FilledButton, 'Áp dụng tất cả');
    expect(tester.widget<FilledButton>(button).onPressed, isNull);
    await tester.tap(find.text('Áp dụng'));
    await tester.pumpAndSettle();
    // Người dùng tự áp dụng: vẫn được nhắc là đề xuất này cần xem lại, và hoàn tác được.
    expect(session.output, 'Tôi hoặc');
    expect(find.text('1 đề xuất cần xem lại'), findsOneWidget);
    await tester.tap(find.text('Hoàn tác'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Bỏ qua'));
    await tester.pumpAndSettle();
    expect(session.output, 'Tôi nhéee');
    expect(find.text('1 đề xuất cần xem lại'), findsNothing);
    expect(find.textContaining('Đã bỏ qua'), findsNothing);
  });

  test(
    'apply all skips suggestions that need review and leaves them pending',
    () {
      const input = 'Tụi mình đã đã đặt vé hoc xong nhéee';
      final session = ReviewSession(input, [
        {...change('pronoun', 0, 'Tụi', 'Bọn'), 'accepted': false},
        change('dup', 9, 'đã ', ''),
        change('hoc', 22, 'hoc', 'học'),
        {...change('elong', 31, 'nhéee', 'hoặc'), 'accepted': false},
      ]);
      expect(session.applyAll(), 2);
      expect(session.output, 'Tụi mình đã đặt vé học xong nhéee');
      expect(session.pendingReview.map((e) => e['id']), ['pronoun', 'elong']);
      expect(session.remaining, 2);
      expect(session.current!['id'], 'pronoun');
      expect(session.applyAll(), 0); // không có gì chắc chắn để áp dụng thêm
      session.undo();
      expect(session.output, input);
      expect(session.remaining, 4);
    },
  );

  testWidgets('apply all button reports skipped review suggestions', (
    tester,
  ) async {
    final session = ReviewSession('Tụi đi hoc', [
      {...change('pronoun', 0, 'Tụi', 'Bọn'), 'accepted': false},
      change('hoc', 7, 'hoc', 'học'),
    ]);
    await display(tester, session);
    await tester.tap(find.text('Áp dụng tất cả'));
    await tester.pumpAndSettle();
    expect(session.output, 'Tụi đi học');
    expect(find.text('Đã áp dụng 1/2 đề xuất'), findsOneWidget);
    expect(
      find.text('Đã bỏ qua 1 đề xuất cần xem lại - chạm để duyệt'),
      findsOneWidget,
    );
  });

  test(
    'offsets survive emoji, insertions, deletion, and a decomposed accent',
    () {
      const input = '🙂 Toi đi đi ho\u0323c';
      final r = ReviewSession(input, [
        change('end', input.runes.length, '', '.'),
        change('repeat', 6, 'đi ', ''),
        change('start', 2, 'Toi', 'Tôi'),
      ]);
      for (var i = 0; i < 3; i++) {
        r.choose(true);
      }
      expect(r.output, '🙂 Tôi đi ho\u0323c.');
      r.undo();
      expect(r.output, '🙂 Tôi đi ho\u0323c');
      r.undo();
      expect(r.output, '🙂 Tôi đi đi ho\u0323c');
      r.undo();
      expect(r.output, input);
      expect(
        () => ReviewSession(input, [change('x', 1, 'Toi', 'Tôi')]),
        throwsFormatException,
      );
    },
  );

  test(
    'optional phrase and word suggestions never apply on top of each other',
    () {
      final r = ReviewSession('trong tai bien', [
        change('a', 10, 'bien', 'biến'),
      ]);
      r.choose(true);
      expect(
        r.addContext([
          change('phase2-phrase', 0, 'trong tai bien', 'trọng tài biên'),
        ]),
        1,
      );
      expect(r.visible.single['id'], 'phase2-phrase');
      r.choose(true);
      expect(r.output, 'trọng tài biên');
      r.undo();
      expect(r.output, 'trong tai biến');
      r.choose(false);
      expect(r.output, 'trong tai biến');
    },
  );

  testWidgets(
    'select the second identical word via its hint, hide hints, undo and share clean text',
    (tester) async {
      final r = ReviewSession('🙂 thich\nthich', [
        change('a', 2, 'thich', 'thích'),
        change('b', 8, 'thich', 'thích'),
      ]);
      String? shared;
      await display(tester, r, share: (text) => shared = text);
      final render = tester.renderObject<RenderParagraph>(document());
      final text = render.text.toPlainText();
      final index = text.lastIndexOf('thích');
      final box = render
          .getBoxesForSelection(
            TextSelection(baseOffset: index, extentOffset: index + 1),
          )
          .first;
      await tester.tapAt(render.localToGlobal(box.toRect().center));
      await tester.pumpAndSettle();
      expect(r.index, 1);
      await tester.tap(find.byType(Switch));
      await tester.pumpAndSettle();
      expect(render.text.toPlainText(), r.input);
      await tester.tap(find.text('Áp dụng'));
      await tester.pumpAndSettle();
      expect(r.output, '🙂 thich\nthích');
      expect(r.index, 0);
      await tester.tap(find.text('Bỏ qua'));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Chia sẻ bản sửa'));
      expect(shared, '🙂 thich\nthích');
      await tester.tap(find.text('Bản gốc'));
      await tester.pumpAndSettle();
      expect(
        tester.widget<SelectableText>(find.byType(SelectableText)).data,
        r.input,
      );
      await tester.tap(find.text('Hoàn tác'));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Hoàn tác'));
      await tester.pumpAndSettle();
      expect(r.remaining, 2);
      expect(r.output, r.input);
    },
  );

  testWidgets('arrows scroll to a distant edit and back on a small screen', (
    tester,
  ) async {
    final prefix = 'thich\n${"Nội dung văn bản.\n" * 100}';
    final r = ReviewSession('${prefix}cuoi', [
      change('a', 0, 'thich', 'thích'),
      change('b', prefix.runes.length, 'cuoi', 'cuối'),
    ]);
    await display(tester, r, size: const Size(320, 568));
    final origin = tester.getTopLeft(document());
    await tester.tap(find.byTooltip('Đề xuất sau'));
    await tester.pumpAndSettle();
    expect(tester.getTopLeft(document()).dy, lessThan(-1000));
    expect(
      tester.getBottomLeft(document()).dy,
      lessThan(tester.getTopLeft(find.text('Áp dụng')).dy),
    );
    await tester.tap(find.byTooltip('Đề xuất trước'));
    await tester.pumpAndSettle();
    expect(tester.getTopLeft(document()), origin);
  });

  testWidgets('a clean document opens without needing an active edit', (
    tester,
  ) async {
    await display(tester, ReviewSession('VNU', []));
    expect(find.text('Không có đề xuất sửa.'), findsOneWidget);
    await tester.tap(find.text('Xem lỗi'));
    await tester.pumpAndSettle();
    expect(tester.widget<RichText>(document()).text.toPlainText(), 'VNU');
  });

  testWidgets(
    'check opens the review and reopening preserves decisions without another request',
    (tester) async {
      SharedPreferences.setMockInitialValues({});
      var requests = 0;
      await tester.pumpWidget(const GrammarCheckApp());
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'Toi');
      final check = find.text('Kiểm tra văn bản');
      await tester.ensureVisible(check);
      await http.runWithClient(
        () async {
          await tester.tap(check);
          await tester.pumpAndSettle();
        },
        () => MockClient((request) async {
          requests++;
          expect(request.url.path, '/v1/check');
          // Cài mới (chưa lưu tùy chọn): Hybrid + chế độ bình luận + mở rộng viết tắt.
          final body = jsonDecode(utf8.decode(request.bodyBytes)) as Map;
          expect(body['model'], 'hybrid');
          expect(body['style'], 'comment');
          expect(body['normalize_abbrev'], isTrue);
          return http.Response.bytes(
            utf8.encode(
              jsonEncode({
                'input': 'Toi',
                'edits': [change('a', 0, 'Toi', 'Tôi')],
                'seconds': 0.1,
                'chunks': 1,
                'mode': 'document',
                'model': 'hybrid',
              }),
            ),
            200,
          );
        }),
      );
      expect(requests, 1);
      expect(find.text('Xem lỗi'), findsOneWidget);
      await tester.tap(find.text('Áp dụng'));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Quay lại soạn thảo'));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Xóa toàn bộ văn bản'));
      await tester.pumpAndSettle();
      expect(find.text('Mở lại kết quả'), findsNothing);
      await tester.tap(find.text('Hoàn tác'));
      await tester.pumpAndSettle();
      final reopen = find.text('Mở lại kết quả');
      await tester.ensureVisible(reopen);
      await tester.tap(reopen);
      await tester.pumpAndSettle();
      await tester.tap(find.text('Bản đã sửa'));
      await tester.pumpAndSettle();
      expect(
        tester.widget<SelectableText>(find.byType(SelectableText)).data,
        'Tôi',
      );
      expect(requests, 1);
    },
  );

  testWidgets('saved settings are kept: comment mode off is respected', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({
      'comment': false,
      'abbreviations': false,
      'model': 'transformer',
    });
    Map? body;
    await tester.pumpWidget(const GrammarCheckApp());
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'Toi');
    final check = find.text('Kiểm tra văn bản');
    await tester.ensureVisible(check);
    await http.runWithClient(
      () async {
        await tester.tap(check);
        await tester.pumpAndSettle();
      },
      () => MockClient((request) async {
        body = jsonDecode(utf8.decode(request.bodyBytes)) as Map;
        return http.Response.bytes(
          utf8.encode(
            jsonEncode({
              'input': 'Toi',
              'edits': [],
              'seconds': 0.1,
              'chunks': 1,
              'mode': 'document',
              'model': 'transformer',
            }),
          ),
          200,
        );
      }),
    );
    expect(body!['style'], 'default');
    expect(body!['normalize_abbrev'], isFalse);
    expect(body!['model'], 'transformer');
  });

  testWidgets('landscape phone still shows the document and footer', (
    tester,
  ) async {
    final r = ReviewSession('Toi', [change('a', 0, 'Toi', 'Tôi')]);
    await display(tester, r, size: const Size(844, 390));
    expect(tester.getSize(document()).height, greaterThan(0));
    expect(find.text('Áp dụng'), findsOneWidget);
  });
}

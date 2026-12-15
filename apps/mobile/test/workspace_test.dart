import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:grammarcheck_mobile/main.dart';

void main() {
  testWidgets('three applications are reachable without an API connection', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(const GrammarCheckApp());
    await tester.pumpAndSettle();
    expect(find.text('Kiểm tra văn bản'), findsOneWidget);
    expect(find.text('Mở TXT'), findsOneWidget);
    expect(find.textContaining('Chỉ gửi văn bản'), findsNothing);
    expect(find.textContaining('máy chủ bạn cấu hình'), findsNothing);
    await tester.tap(find.byIcon(Icons.school_outlined));
    await tester.pumpAndSettle();
    expect(find.text('Mở bài học & câu hỏi'), findsOneWidget);
    await tester.tap(find.byIcon(Icons.dataset_outlined));
    await tester.pumpAndSettle();
    expect(find.text('Chọn CSV / JSONL'), findsOneWidget);
    expect(find.text('Tên cột văn bản'), findsOneWidget);
  });

  testWidgets('public builds hide connection fields despite a saved endpoint', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({
      'endpoint': 'http://old.local:8000',
    });
    await tester.pumpWidget(
      const MaterialApp(
        home: Workspace(publicApiBaseUrl: 'http://10.0.2.2:8002'),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byIcon(Icons.tune));
    await tester.pumpAndSettle();
    expect(find.text('Tùy chọn'), findsOneWidget);
    expect(find.text('Địa chỉ API'), findsNothing);
    expect(find.text('API key (nếu có)'), findsNothing);
    expect(find.text('Mô hình'), findsOneWidget);
  });

  testWidgets('trash clears the full document and undo restores the draft', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(const GrammarCheckApp());
    await tester.pumpAndSettle();
    final field = find.byType(TextField);
    final clear = find.byTooltip('Xóa toàn bộ văn bản');
    final controller = tester.widget<TextField>(field).controller!;
    expect(
      tester
          .widget<IconButton>(
            find.ancestor(
              of: find.byIcon(Icons.delete_outline_rounded),
              matching: find.byType(IconButton),
            ),
          )
          .onPressed,
      isNull,
    );
    await tester.tap(field);
    await tester.pumpAndSettle();
    expect(find.text('Nhập hoặc dán văn bản…'), findsNothing);
    const draft = '🙂 Một câu.\nHai câu.';
    await tester.enterText(field, draft);
    await tester.pump();
    expect(find.text('${draft.runes.length} / 30.000'), findsOneWidget);
    await tester.tap(clear);
    await tester.pumpAndSettle();
    expect(controller.text, isEmpty);
    expect(find.text('0 từ'), findsOneWidget);
    await tester.tap(find.text('Hoàn tác'));
    await tester.pumpAndSettle();
    expect(controller.text, draft);
    await tester.tap(clear);
    await tester.pumpAndSettle();
    await tester.enterText(field, 'Mới');
    await tester.pumpAndSettle();
    expect(find.text('Hoàn tác'), findsNothing);
    expect(controller.text, 'Mới');
  });

  testWidgets('paste replaces selected text and rejects an oversized paste', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    var clipboard = 'thích';
    final messenger = tester.binding.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
      if (call.method == 'Clipboard.getData') return {'text': clipboard};
      return null;
    });
    addTearDown(
      () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
    );
    await tester.pumpWidget(const GrammarCheckApp());
    await tester.pumpAndSettle();
    final field = find.byType(TextField);
    final controller = tester.widget<TextField>(field).controller!;
    await tester.enterText(field, 'Tôi thich đọc');
    controller.selection = const TextSelection(baseOffset: 4, extentOffset: 9);
    await tester.pump();
    await tester.tap(find.text('Dán'));
    await tester.pumpAndSettle();
    expect(controller.text, 'Tôi thích đọc');
    expect(controller.selection, const TextSelection.collapsed(offset: 9));
    expect(tester.widget<TextField>(field).focusNode!.hasFocus, isTrue);
    clipboard = 'a' * 30001;
    await tester.tap(find.text('Dán'));
    await tester.pumpAndSettle();
    expect(controller.text, 'Tôi thích đọc');
    expect(find.text('Văn bản vượt quá 30.000 ký tự.'), findsOneWidget);
  });

  testWidgets('hide keyboard keeps the long draft and restores navigation', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(320, 568);
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const GrammarCheckApp());
    await tester.pumpAndSettle();
    final field = find.byType(TextField);
    final draft = 'Một đoạn văn dài.\n' * 100;
    await tester.enterText(field, draft);
    tester.view.viewInsets = const FakeViewPadding(bottom: 225);
    await tester.pumpAndSettle();
    expect(find.byType(NavigationBar), findsNothing);
    expect(find.text('Kiểm tra văn bản').hitTestable(), findsOneWidget);
    await tester.tap(find.byTooltip('Ẩn bàn phím'));
    await tester.pumpAndSettle();
    expect(tester.widget<TextField>(field).focusNode!.hasFocus, isFalse);
    tester.view.resetViewInsets();
    await tester.pumpAndSettle();
    expect(find.byType(NavigationBar), findsOneWidget);
    expect(tester.widget<TextField>(field).controller!.text, draft);
    expect(find.byTooltip('Ẩn bàn phím'), findsNothing);
  });

  testWidgets('keyboard hides navigation and keeps editor controls reachable', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(390, 844);
    tester.view.viewInsets = const FakeViewPadding(bottom: 340);
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const GrammarCheckApp());
    await tester.pumpAndSettle();
    expect(find.byType(NavigationBar), findsNothing);
    expect(find.text('Kiểm tra văn bản').hitTestable(), findsOneWidget);
    expect(find.text('Mở TXT').hitTestable(), findsOneWidget);
  });
}

import 'dart:async';
import 'dart:convert';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:share_plus/share_plus.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'api.dart';
import 'document_editor.dart';
import 'phase2_assist.dart';
import 'review.dart';
import 'review_session.dart';

void main() => runApp(const GrammarCheckApp());

class GrammarCheckApp extends StatelessWidget {
  const GrammarCheckApp({super.key, this.phase2Assist = false});
  final bool phase2Assist;
  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'GrammarCheck · Tiếng Việt',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      useMaterial3: true,
      colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xff285e48)),
      scaffoldBackgroundColor: editorBackground,
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: Colors.white,
        border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
      ),
      cardTheme: CardThemeData(
        color: Colors.white,
        elevation: 0,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      ),
    ),
    home: Workspace(phase2Assist: phase2Assist),
  );
}

class Workspace extends StatefulWidget {
  const Workspace({
    super.key,
    this.phase2Assist = false,
    this.publicApiBaseUrl = const String.fromEnvironment('PUBLIC_API_BASE_URL'),
  });
  final bool phase2Assist;
  final String publicApiBaseUrl;
  @override
  State<Workspace> createState() => _WorkspaceState();
}

class _WorkspaceState extends State<Workspace> {
  final source = TextEditingController(), terms = TextEditingController();
  final column = TextEditingController(text: 'text');
  final endpoint = TextEditingController(
    text: const String.fromEnvironment(
      'API_BASE_URL',
      defaultValue: 'http://127.0.0.1:8000',
    ),
  );
  final apiKey = TextEditingController();
  String model = 'hybrid', status = '';
  int page = 0, generation = 0;
  // Mặc định cho văn bản mạng xã hội: chế độ bình luận và mở rộng viết tắt (mn -> mọi người) đều bật.
  bool preserve = true, abbreviations = true, comment = true;
  bool busy = false, error = false;
  GrammarApi? active;
  Map<String, dynamic>? result, datasetResult;
  ReviewSession? review;
  List<dynamic> lessons = [];
  final Map<String, int> answers = {};
  Uint8List? datasetBytes;
  String? datasetName;
  static const modes = ['document', 'learn', 'dataset'];
  bool get usesPublicApi => widget.publicApiBaseUrl.isNotEmpty;
  String get settingsTitle => usesPublicApi ? 'Tùy chọn' : 'Kết nối & tùy chọn';

  Map<String, dynamic> get options => {
    'model': model,
    'preserve_style': preserve,
    'normalize_abbrev': abbreviations,
    'style': comment ? 'comment' : 'default',
    'protected_terms': terms.text
        .split('\n')
        .map((s) => s.trim())
        .where((s) => s.isNotEmpty)
        .toList(),
  };

  @override
  void initState() {
    super.initState();
    restore();
  }

  Future<void> restore() async {
    final preferences = await SharedPreferences.getInstance();
    if (!mounted) return;
    setState(() {
      if (!usesPublicApi) {
        endpoint.text = preferences.getString('endpoint') ?? endpoint.text;
      }
      model = preferences.getString('model') ?? 'hybrid';
      comment = preferences.getBool('comment') ?? true;
      preserve = preferences.getBool('preserve') ?? true;
      abbreviations = preferences.getBool('abbreviations') ?? true;
      terms.text = preferences.getString('terms') ?? '';
    });
  }

  Future<void> run(
    Future<String> Function(GrammarApi api, int ticket) action,
  ) async {
    if (busy) return;
    final ticket = ++generation;
    setState(() {
      busy = true;
      error = false;
      status = 'Đang xử lý…';
    });
    try {
      final api = usesPublicApi
          ? GrammarApi(widget.publicApiBaseUrl, '')
          : GrammarApi(endpoint.text, apiKey.text);
      active = api;
      final message = await action(api, ticket);
      if (mounted && ticket == generation) setState(() => status = message);
    } catch (exception) {
      if (mounted && ticket == generation) {
        setState(() {
          error = true;
          status = exception is FormatException
              ? exception.message.toString()
              : exception is TimeoutException
              ? 'Hết thời gian chờ. Hãy chia văn bản nhỏ hơn.'
              : 'Chưa kết nối được API hoặc tệp không đọc được. Kiểm tra kết nối và máy chủ.';
        });
      }
    } finally {
      if (ticket == generation) {
        active?.close();
        active = null;
        if (mounted) setState(() => busy = false);
      }
    }
  }

  void cancel() {
    generation++;
    active?.close();
    active = null;
    setState(() {
      busy = false;
      status = 'Đã hủy chờ kết quả.';
    });
  }

  void invalidate() => setState(() {
    result = null;
    datasetResult = null;
    review = null;
  });

  void edited() {
    ScaffoldMessenger.of(context).removeCurrentSnackBar();
    setState(() {
      result = null;
      review = null;
      status = '';
      error = false;
    });
  }

  void clearDocument() {
    final previous = source.value.copyWith(composing: TextRange.empty);
    final savedResult = result;
    final savedReview = review;
    source.clear();
    edited();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        behavior: SnackBarBehavior.floating,
        content: const Text('Đã xóa văn bản'),
        action: SnackBarAction(
          label: 'Hoàn tác',
          onPressed: () {
            if (!mounted || busy || source.text.isNotEmpty) return;
            setState(() {
              source.value = previous;
              result = savedResult;
              review = savedReview;
              status = '';
              error = false;
            });
          },
        ),
      ),
    );
  }

  Future<void> pasteDocument() async {
    final previous = source.value;
    final currentPage = page;
    try {
      final text = (await Clipboard.getData(Clipboard.kTextPlain))?.text;
      if (!mounted ||
          busy ||
          page != currentPage ||
          source.text != previous.text) {
        return;
      }
      if (text == null || text.isEmpty) {
        throw const FormatException('Không có văn bản để dán.');
      }
      final selection = previous.selection.isValid
          ? previous.selection
          : TextSelection.collapsed(offset: previous.text.length);
      final updated = previous.text.replaceRange(
        selection.start,
        selection.end,
        text,
      );
      if (updated.runes.length > documentLimit) {
        throw const FormatException('Văn bản vượt quá 30.000 ký tự.');
      }
      source.value = TextEditingValue(
        text: updated,
        selection: TextSelection.collapsed(
          offset: selection.start + text.length,
        ),
      );
      edited();
    } on FormatException catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text(e.message)));
      }
    } on PlatformException {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(const SnackBar(content: Text('Không thể dán văn bản.')));
      }
    }
  }

  Future<void> check() => run((api, ticket) async {
    FocusScope.of(context).unfocus();
    if (source.text.trim().isEmpty) {
      throw const FormatException('Vui lòng nhập văn bản.');
    }
    if (source.text.runes.length > documentLimit) {
      throw const FormatException('Văn bản vượt quá 30.000 ký tự.');
    }
    invalidate();
    final data = await api.check({
      'text': source.text,
      'mode': modes[page],
      ...options,
    });
    if (mounted && ticket == generation) {
      final session = ReviewSession(
        data['input'] as String,
        data['edits'] as List,
      );
      setState(() {
        result = data;
        review = session;
      });
      unawaited(openReview());
    }
    return '';
  });

  Future<void> suggestContext(Map<String, dynamic> data) async {
    final neighbors = await askForContext(context);
    if (neighbors == null || !mounted || result != data) return;
    await run((api, ticket) async {
      final suggestions = await fetchContextEdits(api, {
        'text': data['input'],
        'normalize_abbrev': options['normalize_abbrev'],
        'protected_terms': options['protected_terms'],
        ...neighbors,
      });
      if (!mounted || ticket != generation || result != data) return '';
      final added = review!.addContext(suggestions);
      if (added > 0) unawaited(openReview());
      return added == 0
          ? 'Chưa có gợi ý bổ sung phù hợp.'
          : '$added gợi ý theo ngữ cảnh. Chọn từng gợi ý để duyệt.';
    });
  }

  Future<void> pickText() async {
    try {
      final files = await FilePicker.pickFiles(
        type: FileType.custom,
        allowedExtensions: ['txt'],
        withData: true,
      );
      if (files == null || !mounted) return;
      final file = files.files.single;
      if (file.size > 200000 || file.bytes == null) {
        throw const FormatException('Tệp TXT quá lớn hoặc không đọc được.');
      }
      final value = utf8.decode(file.bytes!);
      if (value.runes.length > documentLimit) {
        throw const FormatException('Văn bản vượt quá 30.000 ký tự.');
      }
      source.text = value;
      edited();
    } catch (e) {
      if (mounted) {
        setState(() {
          status = e is FormatException
              ? e.message.toString()
              : 'Không mở được tệp.';
          error = true;
        });
      }
    }
  }

  Future<void> pickDataset() async {
    try {
      final files = await FilePicker.pickFiles(
        type: FileType.custom,
        allowedExtensions: ['csv', 'jsonl'],
        withData: true,
      );
      if (files == null || !mounted) return;
      final file = files.files.single;
      if (file.size > 2 * 1024 * 1024 || file.bytes == null) {
        throw const FormatException('Tệp cần nhỏ hơn 2 MB.');
      }
      setState(() {
        datasetName = file.name;
        datasetBytes = file.bytes;
        datasetResult = null;
        status = '';
      });
    } catch (e) {
      if (mounted) {
        setState(() {
          status = e is FormatException
              ? e.message.toString()
              : 'Không mở được tệp.';
          error = true;
        });
      }
    }
  }

  Future<void> share(String value, {String? filename, String? mime}) async {
    try {
      final box = context.findRenderObject() as RenderBox?;
      await SharePlus.instance.share(
        ShareParams(
          text: filename == null ? value : null,
          files: filename == null
              ? null
              : [XFile.fromData(utf8.encode(value), mimeType: mime)],
          fileNameOverrides: filename == null ? null : [filename],
          sharePositionOrigin: box == null
              ? null
              : box.localToGlobal(Offset.zero) & box.size,
        ),
      );
    } catch (_) {
      if (mounted) {
        setState(() {
          status = 'Chưa chia sẻ được. Bạn có thể sao chép kết quả.';
          error = true;
        });
      }
    }
  }

  Future<void> settings() async {
    ScaffoldMessenger.of(context).removeCurrentSnackBar();
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      builder: (sheetContext) => StatefulBuilder(
        builder: (context, update) => Padding(
          padding: EdgeInsets.fromLTRB(
            24,
            24,
            24,
            MediaQuery.viewInsetsOf(context).bottom + 24,
          ),
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  settingsTitle,
                  style: Theme.of(context).textTheme.titleLarge,
                ),
                const SizedBox(height: 16),
                if (!usesPublicApi) ...[
                  TextField(
                    controller: endpoint,
                    decoration: const InputDecoration(
                      labelText: 'Địa chỉ API',
                      helperText:
                          'Máy thật: dùng IP LAN hoặc HTTPS của máy chủ.',
                    ),
                    keyboardType: TextInputType.url,
                  ),
                  const SizedBox(height: 12),
                  TextField(
                    controller: apiKey,
                    obscureText: true,
                    autocorrect: false,
                    enableSuggestions: false,
                    decoration: const InputDecoration(
                      labelText: 'API key (nếu có)',
                      helperText: 'Chỉ giữ trong phiên mở ứng dụng.',
                    ),
                  ),
                  const SizedBox(height: 12),
                ],
                DropdownButtonFormField<String>(
                  initialValue: model,
                  decoration: const InputDecoration(labelText: 'Mô hình'),
                  items: const [
                    DropdownMenuItem(value: 'ml', child: Text('ML Baseline')),
                    DropdownMenuItem(
                      value: 'bilstm',
                      child: Text('BiLSTM + Attention'),
                    ),
                    DropdownMenuItem(
                      value: 'transformer',
                      child: Text('Transformer ViT5'),
                    ),
                    DropdownMenuItem(
                      value: 'hybrid',
                      child: Text('Hybrid (ViT5 + luật ML)'),
                    ),
                  ],
                  onChanged: (value) => update(() => model = value!),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Bảo toàn văn phong'),
                  value: preserve,
                  onChanged: (value) => update(() => preserve = value),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Mở rộng viết tắt'),
                  value: abbreviations,
                  onChanged: (value) => update(() => abbreviations = value),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Chế độ bình luận'),
                  subtitle: const Text(
                    'Giữ chữ đầu câu, dấu kết câu và biểu cảm như bản gốc.',
                  ),
                  value: comment,
                  onChanged: (value) => update(() => comment = value),
                ),
                TextField(
                  controller: terms,
                  maxLines: 3,
                  decoration: const InputDecoration(
                    labelText: 'Thuật ngữ giữ nguyên',
                    helperText: 'Mỗi dòng một tên riêng hoặc thuật ngữ.',
                  ),
                ),
                const SizedBox(height: 16),
                FilledButton(
                  onPressed: () => Navigator.pop(sheetContext),
                  child: const Text('Lưu & kiểm tra kết nối'),
                ),
              ],
            ),
          ),
        ),
      ),
    );
    if (!mounted) return;
    invalidate();
    await run((api, ticket) async {
      await api.get('/health');
      final preferences = await SharedPreferences.getInstance();
      if (!usesPublicApi) {
        await preferences.setString('endpoint', endpoint.text);
      }
      await preferences.setString('model', model);
      await preferences.setBool('preserve', preserve);
      await preferences.setBool('abbreviations', abbreviations);
      await preferences.setBool('comment', comment);
      await preferences.setString('terms', terms.text);
      return 'Đã lưu kết nối API.';
    });
  }

  Widget editor(double height) => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      SizedBox(
        height: height,
        child: DocumentEditor(
          controller: source,
          busy: busy,
          onOpen: pickText,
          onClear: clearDocument,
          onPaste: pasteDocument,
          onChanged: edited,
        ),
      ),
      const SizedBox(height: 16),
      TextFieldTapRegion(
        child: FilledButton.icon(
          onPressed: busy ? cancel : check,
          style: FilledButton.styleFrom(
            backgroundColor: editorGreen,
            minimumSize: const Size.fromHeight(54),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(16),
            ),
            textStyle: Theme.of(context).textTheme.labelLarge!.copyWith(
              fontSize: 16,
              fontWeight: FontWeight.w600,
            ),
          ),
          icon: busy
              ? const SizedBox.square(
                  dimension: 20,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: Colors.white,
                  ),
                )
              : const Icon(Icons.spellcheck_rounded, size: 22),
          label: Text(busy ? 'Hủy chờ' : 'Kiểm tra văn bản'),
        ),
      ),
    ],
  );

  Future<void> openReview() async {
    final session = review!;
    final lesson = await Navigator.of(context).push<bool>(
      MaterialPageRoute(
        builder: (_) => ReviewScreen(
          session: session,
          onShare: (value) => share(value),
          learning: page == 1,
        ),
      ),
    );
    if (!mounted) return;
    if (lesson == true) await loadLessons();
  }

  Widget resultCard() {
    final data = result!;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        OutlinedButton.icon(
          onPressed: busy ? null : openReview,
          icon: const Icon(Icons.fact_check_outlined),
          label: const Text('Mở lại kết quả'),
        ),
        if (widget.phase2Assist &&
            page == 0 &&
            data['mode'] == 'document' &&
            data['model'] == 'ml' &&
            (data['input'] as String).runes.length <= 2000)
          TextButton.icon(
            onPressed: busy ? null : () => suggestContext(data),
            icon: const Icon(Icons.text_snippet_outlined),
            label: const Text('Gợi ý theo ngữ cảnh'),
          ),
      ],
    );
  }

  Future<void> loadLessons() => run((api, ticket) async {
    final data = await api.get('/v1/lessons');
    if (mounted && ticket == generation) {
      setState(() => lessons = data['lessons'] as List);
    }
    return 'Đã mở thư viện học tiếng Việt.';
  });

  Widget learning() => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      const SizedBox(height: 24),
      Text(
        'Khám phá tiếng Việt',
        style: Theme.of(context).textTheme.titleLarge,
      ),
      const Text('Chính tả · Từ vựng · Ngữ pháp · Giao tiếp'),
      const SizedBox(height: 12),
      OutlinedButton.icon(
        onPressed: busy ? null : loadLessons,
        icon: const Icon(Icons.menu_book),
        label: const Text('Mở bài học & câu hỏi'),
      ),
      for (final dynamic lesson in lessons)
        Card(
          child: Padding(
            padding: const EdgeInsets.all(18),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  lesson['category'] as String,
                  style: const TextStyle(fontSize: 12, color: Colors.black54),
                ),
                const SizedBox(height: 6),
                Text(
                  lesson['title'] as String,
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                const SizedBox(height: 10),
                Text(
                  lesson['explanation'] as String,
                  style: const TextStyle(height: 1.6),
                ),
                for (final example in lesson['examples'] as List)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(example as String),
                  ),
                const Divider(height: 28),
                Text(
                  lesson['question'] as String,
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                for (
                  var index = 0;
                  index < (lesson['choices'] as List).length;
                  index++
                )
                  OutlinedButton(
                    onPressed: () =>
                        setState(() => answers[lesson['id'] as String] = index),
                    child: Text(lesson['choices'][index] as String),
                  ),
                if (answers.containsKey(lesson['id']))
                  Text(
                    '${answers[lesson['id']] == lesson['answer'] ? 'Đúng.' : 'Chưa đúng.'} ${lesson['feedback']}',
                    style: const TextStyle(height: 1.6),
                  ),
              ],
            ),
          ),
        ),
    ],
  );

  Widget dataset() => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      const Text(
        'CSV/JSONL · UTF-8 · tối đa 300 bản ghi, 2 MB và 100.000 ký tự. Giữ bản gốc, thêm bản chuẩn hóa và nhật ký sửa.',
        style: TextStyle(height: 1.6),
      ),
      const SizedBox(height: 18),
      TextField(
        controller: column,
        enabled: !busy,
        decoration: const InputDecoration(labelText: 'Tên cột văn bản'),
        onChanged: (_) => setState(() => datasetResult = null),
      ),
      const SizedBox(height: 12),
      OutlinedButton.icon(
        onPressed: busy ? null : pickDataset,
        icon: const Icon(Icons.folder_open),
        label: Text(datasetName ?? 'Chọn CSV / JSONL'),
      ),
      const SizedBox(height: 12),
      FilledButton.icon(
        onPressed: busy || datasetBytes == null
            ? null
            : () => run((api, ticket) async {
                setState(() => datasetResult = null);
                final data = await api.clean(
                  datasetBytes!,
                  datasetName!,
                  column.text,
                  options,
                );
                if (mounted && ticket == generation) {
                  setState(() => datasetResult = data);
                }
                return 'Đã xử lý ${data['rows']} bản ghi; ${data['changed_rows']} bản ghi thay đổi.';
              }),
        icon: const Icon(Icons.auto_fix_high),
        label: const Text('Chuẩn hóa dữ liệu'),
      ),
      if (datasetResult != null) ...[
        const SizedBox(height: 16),
        OutlinedButton.icon(
          onPressed: () => share(
            datasetResult!['content'] as String,
            filename: datasetResult!['filename'] as String,
            mime: datasetResult!['content_type'] as String,
          ),
          icon: const Icon(Icons.ios_share),
          label: const Text('Lưu / chia sẻ tệp kết quả'),
        ),
        TextButton(
          onPressed: () => Clipboard.setData(
            ClipboardData(text: datasetResult!['content'] as String),
          ),
          child: const Text('Sao chép dữ liệu kết quả'),
        ),
      ],
    ],
  );

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      backgroundColor: editorBackground,
      scrolledUnderElevation: 0,
      centerTitle: false,
      titleSpacing: 18,
      toolbarHeight: 64,
      title: Row(
        children: [
          Container(
            width: 36,
            height: 36,
            decoration: BoxDecoration(
              color: editorGreen,
              borderRadius: BorderRadius.circular(11),
            ),
            child: const Icon(
              Icons.spellcheck_rounded,
              color: Colors.white,
              size: 24,
            ),
          ),
          const SizedBox(width: 10),
          const Flexible(
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Text(
                'GrammarCheck',
                style: TextStyle(
                  fontSize: 22,
                  fontWeight: FontWeight.w800,
                  letterSpacing: -.7,
                  color: Color(0xff153e32),
                ),
              ),
            ),
          ),
        ],
      ),
      actions: [
        IconButton.filled(
          tooltip: settingsTitle,
          style: IconButton.styleFrom(
            backgroundColor: Colors.white,
            foregroundColor: editorGreen,
          ),
          onPressed: busy ? null : settings,
          icon: const Icon(Icons.tune),
        ),
        const SizedBox(width: 13),
      ],
    ),
    body: SafeArea(
      child: Align(
        alignment: Alignment.topCenter,
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 760),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final available =
                  constraints.maxHeight -
                  100 -
                  (result == null ? 0 : 60) -
                  (status.isNotEmpty && !busy ? 90 : 0);
              final height = page == 0 ? available.clamp(172.0, 900.0) : 316.0;
              return ListView(
                key: ValueKey(page),
                padding: const EdgeInsets.fromLTRB(16, 10, 16, 20),
                children: [
                  if (page == 2) dataset() else editor(height),
                  if (busy && page == 2) ...[
                    const SizedBox(height: 16),
                    const LinearProgressIndicator(),
                    TextButton(onPressed: cancel, child: const Text('Hủy chờ')),
                  ],
                  if (status.isNotEmpty && !busy)
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      child: Text(
                        status,
                        style: TextStyle(
                          color: error ? Colors.red.shade800 : editorGreen,
                          height: 1.5,
                        ),
                      ),
                    ),
                  if (result != null && page != 2) ...[
                    const SizedBox(height: 10),
                    resultCard(),
                  ],
                  if (page == 1) learning(),
                ],
              );
            },
          ),
        ),
      ),
    ),
    bottomNavigationBar: MediaQuery.viewInsetsOf(context).bottom > 0
        ? null
        : NavigationBar(
            backgroundColor: Colors.white,
            surfaceTintColor: Colors.transparent,
            indicatorColor: const Color(0xffd9eee2),
            height: 70,
            selectedIndex: page,
            onDestinationSelected: busy
                ? null
                : (value) {
                    FocusScope.of(context).unfocus();
                    ScaffoldMessenger.of(context).removeCurrentSnackBar();
                    setState(() {
                      page = value;
                      status = '';
                    });
                  },
            destinations: const [
              NavigationDestination(
                icon: Icon(Icons.description_outlined),
                selectedIcon: Icon(Icons.description),
                label: 'Tài liệu',
              ),
              NavigationDestination(
                icon: Icon(Icons.school_outlined),
                selectedIcon: Icon(Icons.school),
                label: 'Học tiếng Việt',
              ),
              NavigationDestination(
                icon: Icon(Icons.dataset_outlined),
                selectedIcon: Icon(Icons.dataset),
                label: 'Dữ liệu NLP',
              ),
            ],
          ),
  );

  @override
  void dispose() {
    active?.close();
    for (final controller in [source, terms, column, endpoint, apiKey]) {
      controller.dispose();
    }
    super.dispose();
  }
}

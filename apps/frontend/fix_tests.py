import re
import codecs

path = 'test/services/nlp_service_test.dart'
with codecs.open(path, 'r', 'utf-8') as f:
    content = f.read()

# Replace post() with send() for success responses
def repl_success(m):
    body = m.group(1)
    code = m.group(2)
    # The response is stringified JSON, we need to wrap it into SSE format
    return f'''when(() => mockClient.send(any())).thenAnswer((_) async {{
        return http.StreamedResponse(
            Stream.value(utf8.encode('data: {{"type": "complete", "response": ' + {body} + '}}\\n\\n')),
            {code},
        );
      }});'''

content = re.sub(r'when\(\(\) => mockClient\.post\([\s\S]*?thenAnswer\(\s*\(_\)\s*async\s*=>\s*http\.Response\((.*?), (\d+)\)\);', repl_success, content)

# Replace post() with send() for throw exceptions
content = re.sub(r'when\(\(\) => mockClient\.post\([\s\S]*?thenThrow\((.*?)\);', r'when(() => mockClient.send(any())).thenThrow(\1);', content)

# Replace post() for the capturedBody tests
def repl_capture(m):
    return '''when(() => mockClient.send(any())).thenAnswer((inv) async {
        final request = inv.positionalArguments[0] as http.Request;
        capturedBody = request.body;
        return http.StreamedResponse(
          Stream.value(utf8.encode('data: {"type": "complete", "response": {"jawaban_llm": "ok", "referensi": [], "skor_tertinggi": 0.5}}\\n\\n')),
          200,
        );
      });'''

content = re.sub(r'when\(\(\) => mockClient\.post\([\s\S]*?thenAnswer\(\(inv\)\s*async\s*\{[\s\S]*?return http\.Response\([\s\S]*?200,\s*\);\s*\}\);', repl_capture, content)

with codecs.open(path, 'w', 'utf-8') as f:
    f.write(content)

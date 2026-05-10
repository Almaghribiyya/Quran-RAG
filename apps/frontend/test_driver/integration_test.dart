/// Test driver untuk integration test.
/// 
/// Why: Entry point untuk menjalankan integration test via `flutter drive`.
/// Kegunaan & Manfaat: Menyediakan WidgetDriver dan WebDriver untuk control app secara programmatic.
library;

import 'package:integration_test/integration_test_driver.dart';

Future<void> main() => integrationDriver();

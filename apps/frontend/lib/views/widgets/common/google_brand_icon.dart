import 'package:flutter/material.dart';

class GoogleBrandIcon extends StatelessWidget {
  const GoogleBrandIcon({super.key, this.size = 20});

  final double size;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: size,
      height: size,
      child: CustomPaint(
        painter: _GoogleBrandPainter(),
      ),
    );
  }
}

class _GoogleBrandPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final double s = size.width;
    final Paint paint = Paint()..style = PaintingStyle.fill;
    final double scale = s / 24.0;

    paint.color = const Color(0xFF4285F4);
    final Path bluePath = Path()
      ..moveTo(23.766 * scale, 12.276 * scale)
      ..cubicTo(
        23.766 * scale,
        11.461 * scale,
        23.700 * scale,
        10.641 * scale,
        23.559 * scale,
        9.838 * scale,
      )
      ..lineTo(12.24 * scale, 9.838 * scale)
      ..lineTo(12.24 * scale, 14.459 * scale)
      ..lineTo(18.722 * scale, 14.459 * scale)
      ..cubicTo(
        18.453 * scale,
        15.949 * scale,
        17.589 * scale,
        17.268 * scale,
        16.323 * scale,
        18.106 * scale,
      )
      ..lineTo(16.323 * scale, 21.104 * scale)
      ..lineTo(20.190 * scale, 21.104 * scale)
      ..cubicTo(
        22.461 * scale,
        19.014 * scale,
        23.766 * scale,
        15.927 * scale,
        23.766 * scale,
        12.276 * scale,
      )
      ..close();
    canvas.drawPath(bluePath, paint);

    paint.color = const Color(0xFF34A853);
    final Path greenPath = Path()
      ..moveTo(12.24 * scale, 24.001 * scale)
      ..cubicTo(
        15.477 * scale,
        24.001 * scale,
        18.206 * scale,
        22.938 * scale,
        20.190 * scale,
        21.104 * scale,
      )
      ..lineTo(16.323 * scale, 18.106 * scale)
      ..cubicTo(
        15.252 * scale,
        18.838 * scale,
        13.863 * scale,
        19.252 * scale,
        12.245 * scale,
        19.252 * scale,
      )
      ..cubicTo(
        9.114 * scale,
        19.252 * scale,
        6.459 * scale,
        17.140 * scale,
        5.507 * scale,
        14.300 * scale,
      )
      ..lineTo(1.517 * scale, 14.300 * scale)
      ..lineTo(1.517 * scale, 17.391 * scale)
      ..cubicTo(
        3.554 * scale,
        21.443 * scale,
        7.703 * scale,
        24.001 * scale,
        12.24 * scale,
        24.001 * scale,
      )
      ..close();
    canvas.drawPath(greenPath, paint);

    paint.color = const Color(0xFFFBBC05);
    final Path yellowPath = Path()
      ..moveTo(5.503 * scale, 14.300 * scale)
      ..cubicTo(
        5.002 * scale,
        12.810 * scale,
        5.002 * scale,
        11.196 * scale,
        5.503 * scale,
        9.706 * scale,
      )
      ..lineTo(5.503 * scale, 6.615 * scale)
      ..lineTo(1.517 * scale, 6.615 * scale)
      ..cubicTo(
        -0.186 * scale,
        10.006 * scale,
        -0.186 * scale,
        14.000 * scale,
        1.517 * scale,
        17.391 * scale,
      )
      ..lineTo(5.503 * scale, 14.300 * scale)
      ..close();
    canvas.drawPath(yellowPath, paint);

    paint.color = const Color(0xFFEA4335);
    final Path redPath = Path()
      ..moveTo(12.24 * scale, 4.750 * scale)
      ..cubicTo(
        13.951 * scale,
        4.723 * scale,
        15.604 * scale,
        5.367 * scale,
        16.843 * scale,
        6.549 * scale,
      )
      ..lineTo(20.270 * scale, 3.123 * scale)
      ..cubicTo(
        18.100 * scale,
        1.086 * scale,
        15.221 * scale,
        -0.034 * scale,
        12.24 * scale,
        0.001 * scale,
      )
      ..cubicTo(
        7.703 * scale,
        0.001 * scale,
        3.554 * scale,
        2.558 * scale,
        1.517 * scale,
        6.615 * scale,
      )
      ..lineTo(5.503 * scale, 9.706 * scale)
      ..cubicTo(
        6.451 * scale,
        6.862 * scale,
        9.109 * scale,
        4.750 * scale,
        12.24 * scale,
        4.750 * scale,
      )
      ..close();
    canvas.drawPath(redPath, paint);
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

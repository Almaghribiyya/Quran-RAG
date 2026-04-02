import 'package:flutter/material.dart';

class AuthCtaButton extends StatefulWidget {
  const AuthCtaButton({
    super.key,
    required this.onPressed,
    required this.child,
    required this.backgroundColor,
    required this.borderColor,
    this.enabled = true,
    this.borderRadius = 12,
    this.minHeight = 54,
    this.padding = const EdgeInsets.symmetric(vertical: 16, horizontal: 20),
  });

  final VoidCallback onPressed;
  final Widget child;
  final Color backgroundColor;
  final Color borderColor;
  final bool enabled;
  final double borderRadius;
  final double minHeight;
  final EdgeInsets padding;

  @override
  State<AuthCtaButton> createState() => _AuthCtaButtonState();
}

class _AuthCtaButtonState extends State<AuthCtaButton>
    with SingleTickerProviderStateMixin {
  late final AnimationController _scaleCtrl;
  late final Animation<double> _scaleAnim;

  @override
  void initState() {
    super.initState();
    _scaleCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 100),
      lowerBound: 0.0,
      upperBound: 0.02,
    );
    _scaleAnim = Tween<double>(begin: 1.0, end: 0.98).animate(
      CurvedAnimation(parent: _scaleCtrl, curve: Curves.easeOut),
    );
  }

  @override
  void dispose() {
    _scaleCtrl.dispose();
    super.dispose();
  }

  void _onTapDown(TapDownDetails _) {
    if (!widget.enabled) return;
    _scaleCtrl.forward();
  }

  void _onTapUp(TapUpDetails _) {
    _scaleCtrl.reverse();
    if (widget.enabled) {
      widget.onPressed();
    }
  }

  void _onTapCancel() => _scaleCtrl.reverse();

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _scaleAnim,
      builder: (context, child) {
        return Transform.scale(
          scale: _scaleAnim.value,
          child: child,
        );
      },
      child: GestureDetector(
        onTapDown: _onTapDown,
        onTapUp: _onTapUp,
        onTapCancel: _onTapCancel,
        child: Container(
          width: double.infinity,
          constraints: BoxConstraints(minHeight: widget.minHeight),
          padding: widget.padding,
          decoration: BoxDecoration(
            color: widget.backgroundColor,
            borderRadius: BorderRadius.circular(widget.borderRadius),
            border: Border.all(color: widget.borderColor),
          ),
          child: widget.child,
        ),
      ),
    );
  }
}

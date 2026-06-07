import sys, traceback
sys.path.insert(0, "src/ui")
sys.path.insert(0, ".")

try:
    import gradio as gr
    print("gradio version:", gr.__version__)
except Exception:
    traceback.print_exc()
    sys.exit(1)

# Try building the theme exactly as app.py does
try:
    theme = gr.themes.Soft(
        primary_hue="blue", secondary_hue="indigo", neutral_hue="slate",
    ).set(
        body_background_fill="#f8fafc",
        block_background_fill="#ffffff",
        block_border_color="#1e3a8a",
        button_primary_background_fill="#1e3a8a",
        button_primary_background_fill_hover="#1e40af",
        button_primary_text_color="#ffffff",
        input_background_fill="#ffffff",
    )
    print("Theme OK:", type(theme))
except Exception:
    print("THEME BUILD FAILED:")
    traceback.print_exc()

# Now try importing/building the actual app Blocks (without launching)
try:
    import importlib
    import os
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    spec = importlib.util.spec_from_file_location("ui_app", "src/ui/app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print("app.py executed OK; demo =", mod.demo)
    print("Number of components:", len(mod.demo.blocks))
except Exception:
    print("APP BUILD FAILED:")
    traceback.print_exc()

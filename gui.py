import asyncio
import os
import sys
import time

from dotenv import load_dotenv

# Gradio has its own analytics setting, independent of Logfire.
load_dotenv()
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import logfire
from service_layer import run_analysis_pipeline
from lib.mission_utils import completion_summary, logfire_send_override, mission_exit_code
from lib.ui_bridge import UIBridge, PhaseUpdate

PHASE_ICONS = {"running": "⏳", "done": "✅", "error": "❌"}
PHASE_PROGRESS = {1: 0.1, 2: 0.2, 3: 0.4, 4: 0.6, 5: 0.8, 6: 0.9}
# Throttle UI updates so the log doesn't flicker or overwrite (max ~6/sec)
LOG_UPDATE_INTERVAL = 0.18


async def run_analysis(file_obj, sql_conn, sheet_name, refresh_family=None, progress=gr.Progress()):
    queue = asyncio.Queue()
    bridge = UIBridge(queue)

    if not (file_obj or sql_conn):
        yield "⚠️ Please provide a file or a SQL connection string.", "", None
        return

    source = sql_conn or getattr(file_obj, "name", file_obj)
    mission_task = asyncio.create_task(
        run_analysis_pipeline(source, target_sheet=sheet_name, is_sql=bool(sql_conn), bridge=bridge,
                              refresh_family=refresh_family or None)
    )

    status_lines = ["🚀 Mission Started..."]
    last_progress_value = 0.0
    last_progress_desc = ""
    last_yield_time = 0.0
    pending_update = False

    while not mission_task.done():
        try:
            update = await asyncio.wait_for(queue.get(), timeout=0.12)
            if isinstance(update, PhaseUpdate):
                icon = PHASE_ICONS[update.status]
                new_line = f"{icon} [{update.label}] {update.detail}"
                status_lines.append(new_line)
                print(f"[UI UPDATE] {new_line}")
                sys.stdout.flush()

                pval = PHASE_PROGRESS.get(update.phase, 0.5)
                pdesc = f"Phase {update.phase}: {update.label}"
                if update.status != "error" and (pval != last_progress_value or pdesc != last_progress_desc):
                    progress(pval, desc=pdesc)
                    last_progress_value, last_progress_desc = pval, pdesc
                pending_update = True
        except asyncio.TimeoutError:
            pass

        now = time.monotonic()
        if pending_update and (now - last_yield_time) >= LOG_UPDATE_INTERVAL:
            status_log = "\n".join(status_lines)
            yield status_log, "", None
            last_yield_time = now
            pending_update = False

    # Drain any remaining updates
    while True:
        try:
            update = queue.get_nowait()
            if isinstance(update, PhaseUpdate):
                icon = PHASE_ICONS[update.status]
                status_lines.append(f"{icon} [{update.label}] {update.detail}")
        except asyncio.QueueEmpty:
            break

    try:
        result = await mission_task
        status_log = "\n".join(status_lines)
        summary = completion_summary(result)
        if mission_exit_code(result) == 0:
            progress(1.0, desc="Mission complete")
        print(summary)
        yield f"{status_log}\n\n{summary}", result["narrative"], result["pptx_path"]
    except Exception:
        yield "\n".join(status_lines) + "\n\nMission execution failed.", "", None


# --- UI Layout ---
with gr.Blocks(title="Agentic Data Analyst", theme="soft") as demo:
    gr.Markdown("# 🧠 Agentic Data Analyst")
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="Upload Dataset")
            sql_input = gr.Textbox(label="OR SQL Connection")
            sheet_input = gr.Textbox(label="Target Sheet (Optional)")
            family_input = gr.Textbox(label="Refresh family (optional, SQL or multi-sheet only)")
            analyze_btn = gr.Button("🚀 Start Mission", variant="primary")
            
        with gr.Column(scale=2):
            # Using Textbox with autoscroll prevents text overlap and mixing
            status_output = gr.Textbox(
                label="Mission Progress Log", 
                lines=15, 
                max_lines=30, 
                interactive=False, 
                autoscroll=True
            )
            
    with gr.Row():
        with gr.Column():
            report_output = gr.Markdown()
        with gr.Column():
            file_output = gr.File(label="Download PPTX")

    analyze_btn.click(
        fn=run_analysis,
        inputs=[file_input, sql_input, sheet_input, family_input],
        outputs=[status_output, report_output, file_output],
        show_progress="full",
        show_progress_on=file_output,
    )


def main() -> None:
    logfire.configure(send_to_logfire=logfire_send_override())
    demo.launch()


if __name__ == "__main__":
    main()

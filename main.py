import asyncio
import argparse
import logging
from lib.mission_utils import completion_summary, logfire_send_override, mission_exit_code
import logfire
from dotenv import load_dotenv
from service_layer import run_analysis_pipeline

async def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic Data Analyst — Executive Analysis.")
    # Generic 'source' instead of 'file_path'
    parser.add_argument("source", help="Path to dataset (.xlsx, .csv) OR Database URL (sqlite://...)")
    parser.add_argument("--sheet", help="Target sheet name")
    parser.add_argument("--refresh-family", help="Share planning history across compatible SQL or workbook refreshes")
    parser.add_argument("--no-pptx", action="store_true", help="Return reviewed analysis without a presentation")
    args = parser.parse_args()

    load_dotenv()
    logging.getLogger("pydantic").setLevel(logging.ERROR)
    logfire.configure(send_to_logfire=logfire_send_override())

    # Detect if it's a SQL Connection String
    is_sql = "://" in args.source
    
    result = await run_analysis_pipeline(args.source, target_sheet=args.sheet, is_sql=is_sql,
                                         refresh_family=args.refresh_family, render_presentation=not args.no_pptx)
    print(completion_summary(result))
    if (args.no_pptx or result["presentation_status"] == "failed") and result["analytical_result"] is not None:
        print(result["analytical_result"].model_dump_json(indent=2))
    return mission_exit_code(result)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

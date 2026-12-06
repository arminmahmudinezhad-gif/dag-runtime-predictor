"""Compatibility entry point for the current shared-source report builder.

Run: python scripts/export_report_pdf.py
The historical ad-hoc Markdown exporter has been replaced by the portable report builder.
"""
from build_research_report import main

if __name__ == '__main__':
    main()

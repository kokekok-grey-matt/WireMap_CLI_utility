WIREMAP UTILITY README

OVERVIEW AND PURPOSE

WireMap-utility is a singular menu driven python program made for 2D Wi-Fi RSSI spatial mapping, grid coverage analysis, and access point distance checking. It takes RSSI coordinate spreadsheets (like CSV, JSON, or delimited text), optional floorplan image in PNG or JPEG, polygon boundary vertices of the floor or room, and optional access point coordinates, and then cleans the data and plots all the outputs into an outputs folder. It can be invoked directly from the terminal or from Python IDLE without needing any extra .py helper files.

WHAT IS INCLUDED

- code.py: The main singular Python script containing all input validation, shoelace area calculation, polygon filtering, grid coverage analysis, CLI statistics, and matplotlib plotting.
- test_run.txt: Pre-configured Direct Run input file for testing the dataset rssi.csv across 2 floors in 1 building, using metres and floor-plan.jpeg as background.
- template_run.txt: A blank template configuration file showing how to structure your own run.txt for Direct Run mode.
- outputs folder: Contains the cleaned RSSI CSV files, spatial heatmaps, grid coverage zone plots, RSSI histograms, AP vs distance scatter plots, and per-run log and error log files.
- report_172.docx: Full technical report with abstract, table of contents, methodology, tables, generated plots, pros and cons, limitations, and conclusion.
- REQUIREMENTS.txt: Lists all required Python libraries and terminal install commands for Windows, Linux Ubuntu, and Python IDLE.
- CAPABILITIES_AND_LIMITATIONS.txt: Explains what the program can actually do and what its known technical limitations are.
- EXPLANATION_OF_CONTENTS_AND_OPERATIONS.txt: Detailed breakdown of every file, folder, and internal operation inside WireMap-utility.
- NECESSARY_INSTRUCTIONS.txt: Step-by-step instructions to run the program in Direct Run or Incremental Run mode.

QUICK START STEPS

1. Make sure Python 3 and the required libraries from REQUIREMENTS.txt are installed on your system.
2. Put code.py, test_run.txt, rssi.csv, and floor-plan.jpeg in the same working directory.
3. Run python3 code.py from terminal, or open code.py in IDLE and press F5 to run.
4. Type y at Start?[y/n]:, then type d for Direct Run, then type y for test mode yes or no.
5. Check the outputs folder for all generated PNG plots, cleaned CSVs, run_log, and error_log files.

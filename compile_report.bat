@echo off
REM Compile LaTeX report to PDF
REM Requires pdflatex to be installed (MiKTeX or TeX Live)

echo ========================================
echo Compiling LaTeX Report
echo ========================================
echo.

REM Check if pdflatex is available
where pdflatex >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: pdflatex not found!
    echo.
    echo Please install MiKTeX or TeX Live:
    echo   - MiKTeX: https://miktex.org/download
    echo   - TeX Live: https://www.tug.org/texlive/
    echo.
    pause
    exit /b 1
)

echo Compiling report.tex...
echo.

REM First pass
pdflatex -interaction=nonstopmode report.tex

REM Second pass for references
pdflatex -interaction=nonstopmode report.tex

REM Clean up auxiliary files
echo.
echo Cleaning up auxiliary files...
del report.aux report.log report.out 2>nul

if exist report.pdf (
    echo.
    echo ========================================
    echo SUCCESS! PDF generated: report.pdf
    echo ========================================
    echo.
    echo Opening PDF...
    start report.pdf
) else (
    echo.
    echo ========================================
    echo ERROR: PDF generation failed
    echo ========================================
    echo Check the output above for errors
    echo.
)

pause

<#
.SYNOPSIS
    Start run.bat with or without Administrator rights (for the VS Code F5 configs).

.DESCRIPTION
    Used by the VS Code launch configurations (.vscode/launch.json).
      * Default / -NoAdmin: normal (non-elevated) console - Vietnamese IME works.
      * Without -NoAdmin: UAC / Administrator console - needed for Androws, but the
        Vietnamese IME usually does not work in elevated apps.
    The tool always runs in its own console window.

.EXAMPLE
    powershell -NoProfile -File tools/run_as_admin.ps1 -NoAdmin
    powershell -NoProfile -File tools/run_as_admin.ps1 -NoAdmin -DryRun
    powershell -NoProfile -File tools/run_as_admin.ps1
#>
[CmdletBinding()]
param(
    # Start run.bat in normal (non-elevated) mode instead of Administrator mode.
    [switch]$NoAdmin,

    # Print the command instead of starting it (for checking the setup).
    [switch]$DryRun,

    # Extra arguments for run.bat / Step 1, e.g. -RunArgs '--interval','1.0'.
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RunArgs
)

$root = Split-Path -Parent $PSScriptRoot
$bat = Join-Path $root 'run.bat'
if (-not (Test-Path -LiteralPath $bat)) {
    Write-Host "run.bat not found at $bat"
    exit 1
}

$argumentLine = '/c call "' + $bat + '"'
if ($RunArgs -and $RunArgs.Count -gt 0) {
    $argumentLine += ' ' + ($RunArgs -join ' ')
}

if ($NoAdmin) {
    $env:SEIKOU_NO_ADMIN = '1'  # run.bat skips its admin prompt / elevation
    $verb = 'Open'
    $mode = 'normal (no Administrator - Vietnamese IME works)'
} else {
    Remove-Item Env:\SEIKOU_NO_ADMIN -ErrorAction SilentlyContinue
    $verb = 'RunAs'
    $mode = 'Administrator (accept the UAC prompt if asked)'
}

if ($DryRun) {
    Write-Host "Would start $mode : cmd.exe $argumentLine"
    exit 0
}

try {
    Start-Process -FilePath 'cmd.exe' -ArgumentList $argumentLine `
        -WorkingDirectory $root -Verb $verb -ErrorAction Stop
    Write-Host "Started run.bat - $mode."
}
catch {
    Write-Host "Could not start run.bat ($mode): $($_.Exception.Message)"
    exit 1
}

<#
.SYNOPSIS
    Start run.bat with Administrator rights (UAC).

.DESCRIPTION
    Used by the VS Code F5 launch configuration (.vscode/launch.json). The
    elevated tool runs in its own console window, because an elevated process
    cannot inherit the non-elevated VS Code terminal.

.EXAMPLE
    powershell -NoProfile -File tools/run_as_admin.ps1
    powershell -NoProfile -File tools/run_as_admin.ps1 -DryRun
#>
[CmdletBinding()]
param(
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

if ($DryRun) {
    Write-Host "Would start elevated: cmd.exe $argumentLine"
    exit 0
}

try {
    Start-Process -FilePath 'cmd.exe' -ArgumentList $argumentLine `
        -WorkingDirectory $root -Verb RunAs -ErrorAction Stop
    Write-Host 'Started run.bat with Administrator rights (accept the UAC prompt if asked).'
}
catch {
    Write-Host "Could not start as Administrator: $($_.Exception.Message)"
    exit 1
}

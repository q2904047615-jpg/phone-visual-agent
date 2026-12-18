# Install (or update) the daily task that copies the newest server backup to this PC.
#   powershell -ExecutionPolicy Bypass -File ops\windows\install_backup_pull_task.ps1
# Copies pull_backups.py and the backup checker it imports into a stable folder, so the
# task does not depend on a git checkout, then registers PhoneVisualAgent-BackupPull:
# daily at 03:40 (after the 02:15 server backup), and as soon as possible after a missed run.
param(
    [string]$PythonExecutable = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'),
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'PhoneVisualAgent\backup-pull'),
    [string]$Destination = 'D:\PhoneAgentBackups',
    [string]$At = '03:40',
    [string]$TaskName = 'PhoneVisualAgent-BackupPull'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$sources = @(
    (Join-Path $PSScriptRoot 'pull_backups.py'),
    (Join-Path $repo 'poc\evals\production_backup.py'),
    (Join-Path $repo 'poc\evals\runtime_sqlite_backup.py')
)
foreach ($path in $sources + @($PythonExecutable)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}
$pythonw = Join-Path (Split-Path $PythonExecutable) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonw)) { throw 'pythonw.exe is needed to run without a console window.' }
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($path in $sources) { Copy-Item -LiteralPath $path -Destination $InstallDir -Force }
$script = Join-Path $InstallDir 'pull_backups.py'

$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$action = New-ScheduledTaskAction -Execute $pythonw -Argument ('-B "{0}" --dest "{1}"' -f $script, $Destination) -WorkingDirectory $InstallDir
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 30) `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$task = New-ScheduledTask -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
    -Description 'Copy the newest phone-agent server backup to this PC and check it (ops/windows/pull_backups.py).'
Register-ScheduledTask -TaskName $TaskName -InputObject $task -Force | Out-Null
Write-Output "Installed $TaskName -> $script (daily $At, copies to $Destination)"

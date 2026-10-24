param(
    [Parameter(Mandatory=$true)][string]$ArchivePath,
    [Parameter(Mandatory=$true)][string]$Revision,
    [Parameter(Mandatory=$true)][string]$PythonExecutable,
    [Parameter(Mandatory=$true)][string]$JournalSource,
    [Parameter(Mandatory=$true)][string]$SshHost,
    [Parameter(Mandatory=$true)][string]$SshKey,
    [Parameter(Mandatory=$true)][string]$ServerRelease,
    [string]$BaseUrl = 'https://agent.jianlizhineng.cn',
    [string]$Destination = (Join-Path $env:LOCALAPPDATA 'PhoneVisualAgent\connector'),
    [string]$TaskName = 'PhoneVisualAgent-DeviceConnector'
)
$ErrorActionPreference = 'Stop'
if ($Revision -notmatch '^[a-f0-9]{40}$') { throw 'Full revision required.' }
foreach ($path in @($ArchivePath, $PythonExecutable, $JournalSource, $SshKey)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}
$pythonw = Join-Path (Split-Path $PythonExecutable) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonw)) { throw 'pythonw.exe required for hidden interactive execution.' }
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    throw 'Task already exists; inspect it before replacing it.'
}
if (Test-Path -LiteralPath $Destination) { throw 'Destination exists; preserve it and inspect before reinstalling.' }
$root = New-Item -ItemType Directory -Path $Destination
$release = Join-Path $root.FullName ('releases\' + $Revision)
New-Item -ItemType Directory -Path $release -Force | Out-Null
Expand-Archive -LiteralPath $ArchivePath -DestinationPath $release
Set-Content -LiteralPath (Join-Path $release 'REVISION') -Value $Revision -Encoding Ascii
$launcher = Join-Path $root.FullName 'windows_connector_start.py'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'windows_connector_start.py') -Destination $launcher
$journal = Join-Path $root.FullName 'windows.sqlite3'
# Preserve command IDs/receipts and unknown-action protection; never create a blank journal.
$backupCode = @'
import sqlite3,sys
from pathlib import Path
source=sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True)
target=sqlite3.connect(sys.argv[2])
source.backup(target)
assert target.execute('pragma integrity_check').fetchone()[0]=='ok'
source.close(); target.close()
'@
& $PythonExecutable -B -c $backupCode $JournalSource $journal
if ($LASTEXITCODE -ne 0) { throw 'Journal backup failed; task was not installed.' }
$configPath = Join-Path $root.FullName 'config.json'
@{
    release_root=$release; revision=$Revision; server_release=$ServerRelease;
    base_url=$BaseUrl; connector_id='windows-local-01'; device_id='device-local-01';
    journal=$journal; log=(Join-Path $root.FullName 'connector.log');
    ssh_executable=(Join-Path $env:WINDIR 'System32\OpenSSH\ssh.exe');
    ssh_host=$SshHost; ssh_key=$SshKey
} | ConvertTo-Json | Set-Content -LiteralPath $configPath -Encoding UTF8
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$trigger.Delay = 'PT20S'
$action = New-ScheduledTaskAction -Execute $pythonw -Argument ('-B "{0}" --config "{1}"' -f $launcher, $configPath) -WorkingDirectory $root.FullName
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$task = New-ScheduledTask -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
    -Description 'Authenticated phone device connector. Runs in this user desktop; never starts seller main.exe. Pinned release and persistent delivery journal.'
Register-ScheduledTask -TaskName $TaskName -InputObject $task | Out-Null
Export-ScheduledTask -TaskName $TaskName | Set-Content -LiteralPath (Join-Path $root.FullName 'scheduled-task.xml') -Encoding UTF8
[pscustomobject]@{TaskName=$TaskName;Destination=$root.FullName;Revision=$Revision;Started=$false} | ConvertTo-Json

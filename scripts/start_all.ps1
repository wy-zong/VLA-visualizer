$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$BackendPython = Join-Path $Root ".venv\Scripts\python.exe"
$FrontendRoot = Join-Path $Root "frontend"
$CommandShell = if ($env:ComSpec) { $env:ComSpec } else { "cmd.exe" }

if (-not (Test-Path $BackendPython)) {
    throw "Backend Python was not found at $BackendPython. Create the project .venv before running this script."
}

if (-not (Test-Path $FrontendRoot)) {
    throw "Frontend directory was not found at $FrontendRoot."
}

if (-not ("TerminalProcessJob" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class TerminalProcessJob
{
    private const int JobObjectExtendedLimitInformation = 9;
    private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool CloseHandle(IntPtr hObject);

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IO_COUNTERS
    {
        public ulong ReadOperationCount;
        public ulong WriteOperationCount;
        public ulong OtherOperationCount;
        public ulong ReadTransferCount;
        public ulong WriteTransferCount;
        public ulong OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }

    public static IntPtr CreateKillOnCloseJob()
    {
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero)
        {
            throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        }

        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        int length = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
        IntPtr infoPtr = Marshal.AllocHGlobal(length);

        try
        {
            Marshal.StructureToPtr(info, infoPtr, false);
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, infoPtr, (uint)length))
            {
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
            }
        }
        finally
        {
            Marshal.FreeHGlobal(infoPtr);
        }

        return job;
    }
}
"@
}

$script:ProcessJobHandle = [TerminalProcessJob]::CreateKillOnCloseJob()
$script:Services = @()
$script:IsCleaningUp = $false

function Join-ProcessArguments {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $ArgumentList
    )

    $escapedArguments = foreach ($argument in $ArgumentList) {
        if ($argument -notmatch '[\s"]') {
            $argument
        }
        else {
            '"' + ($argument -replace '"', '\"') + '"'
        }
    }

    return ($escapedArguments -join " ")
}

function Start-DevService {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Name,

        [Parameter(Mandatory = $true)]
        [string] $FilePath,

        [Parameter(Mandatory = $true)]
        [string[]] $ArgumentList,

        [Parameter(Mandatory = $true)]
        [string] $WorkingDirectory
    )

    Write-Host "Starting $Name..."

    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $FilePath
    $startInfo.Arguments = Join-ProcessArguments -ArgumentList $ArgumentList
    $startInfo.WorkingDirectory = $WorkingDirectory
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $false

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo

    if (-not $process.Start()) {
        throw "Failed to start $Name."
    }

    if (-not [TerminalProcessJob]::AssignProcessToJobObject($script:ProcessJobHandle, $process.Handle)) {
        Write-Warning "Could not attach $Name to the terminal lifecycle. Cleanup will still run on script exit."
    }

    $script:Services += [pscustomobject]@{
        Name = $Name
        Process = $process
    }

    return $process
}

function Get-ChildProcessIds {
    param(
        [Parameter(Mandatory = $true)]
        [int] $ParentProcessId
    )

    $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $ParentProcessId" -ErrorAction SilentlyContinue)

    foreach ($child in $children) {
        [int] $child.ProcessId
        Get-ChildProcessIds -ParentProcessId ([int] $child.ProcessId)
    }
}

function Stop-ProcessTree {
    param(
        [Parameter(Mandatory = $true)]
        [System.Diagnostics.Process] $Process
    )

    $processIds = @()

    try {
        $processIds += Get-ChildProcessIds -ParentProcessId $Process.Id
    }
    catch {
        Write-Warning "Could not enumerate child processes for PID $($Process.Id): $($_.Exception.Message)"
    }

    $processIds += $Process.Id
    $processIds = @($processIds | Select-Object -Unique)

    foreach ($processId in $processIds) {
        try {
            $runningProcess = Get-Process -Id $processId -ErrorAction Stop
            Stop-Process -Id $runningProcess.Id -Force -ErrorAction Stop
        }
        catch [Microsoft.PowerShell.Commands.ProcessCommandException] {
        }
        catch [System.ArgumentException] {
        }
        catch {
            Write-Warning "Could not stop PID ${processId}: $($_.Exception.Message)"
        }
    }
}

function Stop-DevServices {
    if ($script:IsCleaningUp) {
        return
    }

    $script:IsCleaningUp = $true

    if ($script:Services.Count -gt 0) {
        Write-Host ""
        Write-Host "Stopping development services..."
    }

    if ($script:ProcessJobHandle -and $script:ProcessJobHandle -ne [IntPtr]::Zero) {
        [TerminalProcessJob]::CloseHandle($script:ProcessJobHandle) | Out-Null
        $script:ProcessJobHandle = [IntPtr]::Zero
    }

    Start-Sleep -Milliseconds 300

    foreach ($service in $script:Services) {
        if (-not $service.Process.HasExited) {
            Stop-ProcessTree -Process $service.Process
        }
    }
}

$exitCode = 0
$serviceExited = $false

try {
    Start-DevService `
        -Name "backend" `
        -FilePath $BackendPython `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--reload", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8001") `
        -WorkingDirectory $Root | Out-Null

    Start-DevService `
        -Name "frontend" `
        -FilePath $CommandShell `
        -ArgumentList @("/d", "/s", "/c", "npm.cmd run dev") `
        -WorkingDirectory $FrontendRoot | Out-Null

    Write-Host ""
    Write-Host "Backend:  http://127.0.0.1:8001"
    Write-Host "Frontend: http://127.0.0.1:5173"
    Write-Host "Press Ctrl+C or close this terminal to stop both services."
    Write-Host ""

    while (-not $serviceExited) {
        Start-Sleep -Milliseconds 500

        foreach ($service in $script:Services) {
            if ($service.Process.HasExited) {
                $exitCode = $service.Process.ExitCode
                Write-Host "$($service.Name) exited with code $exitCode."
                $serviceExited = $true
                break
            }
        }
    }
}
finally {
    Stop-DevServices
}

if ($exitCode -ne 0) {
    exit $exitCode
}

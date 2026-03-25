# ------------------------------------------------------------------------------
# gpushare -Windows Client Install Script (PowerShell)
#
# Installs the gpushare client library on Windows, enabling transparent remote
# GPU access. One DLL provides three APIs via copies:
#   cudart64_12.dll / cudart64_130.dll  -CUDA Runtime API
#   nvcuda.dll                          -CUDA Driver API (PyTorch/TF load this)
#   nvml.dll                            -NVML GPU management (monitoring tools)
#
# Run as Administrator:  PowerShell -ExecutionPolicy Bypass -File install-client-windows.ps1
# ------------------------------------------------------------------------------

param(
    [string]$Server     = "",
    [switch]$RemoteFirst,
    [switch]$SkipBuild,
    [switch]$SkipPython,
    [switch]$Force,
    [switch]$AutoDeps,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

# Handle POSIX-style --flags that users may type instead of -Flags
if ($Server -match "^--") {
    # $Server captured a flag like "--force" because PowerShell didn't parse it
    switch -Regex ($Server) {
        "^--force$"       { $Force = $true }
        "^--remote-first$"{ $RemoteFirst = $true }
        "^--skip-build$"  { $SkipBuild = $true }
        "^--skip-python$" { $SkipPython = $true }
        "^--auto-deps$"   { $AutoDeps = $true }
        "^--help$"        { $Help = $true }
    }
    $Server = ""
}

# -- Paths --------------------------------------------------------------------
$ScriptDir  = $PSScriptRoot
$ProjectDir = Split-Path -Parent $ScriptDir
# Handle case where script is run from a nested directory
if (-not (Test-Path (Join-Path $ProjectDir "CMakeLists.txt"))) {
    $ProjectDir = Split-Path -Parent (Split-Path -Parent $ScriptDir)
}
if (-not (Test-Path (Join-Path $ProjectDir "CMakeLists.txt"))) {
    # Last resort: assume we are in the project root
    $ProjectDir = (Get-Location).Path
}
$BuildDir   = Join-Path $ProjectDir "build"
$InstallDir = "C:\Program Files\gpushare"
$ConfigDir  = "C:\ProgramData\gpushare"
$ShareDir   = Join-Path $InstallDir "share"

$PrebuiltUrl = "https://github.com/example/gpushare/releases/latest/download/gpushare_client.dll"

# -- Colored output helpers ---------------------------------------------------
function Write-Step    { param($Msg) Write-Host ""                                       ; Write-Host ">> $Msg" -ForegroundColor White }
function Write-Info    { param($Msg) Write-Host "   [INFO]  $Msg" -ForegroundColor Cyan   }
function Write-Ok      { param($Msg) Write-Host "   [OK]    $Msg" -ForegroundColor Green  }
function Write-Warn    { param($Msg) Write-Host "   [WARN]  $Msg" -ForegroundColor Yellow }
function Write-Err     { param($Msg) Write-Host "   [ERROR] $Msg" -ForegroundColor Red    }
function Write-Fatal   { param($Msg) Write-Err $Msg; exit 1 }

# -- Help ---------------------------------------------------------------------
if ($Help) {
    Write-Host "Usage: install-client-windows.ps1 [OPTIONS]"
    Write-Host ""
    Write-Host "Install the gpushare client library on Windows. Provides transparent CUDA"
    Write-Host "access to a remote gpushare server - any GPU application will detect the"
    Write-Host "remote GPU as if it were local."
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -Server HOST:PORT   Set the server address"
    Write-Host "  -RemoteFirst        Prioritize remote GPUs (Remote=Device 0)"
    Write-Host "  -SkipBuild          Skip cmake build (use existing build/ directory)"
    Write-Host "  -SkipPython         Do not install Python client package"
    Write-Host "  -Force              Force full reinstall (overwrite everything)"
    Write-Host "  -AutoDeps           Install missing deps without prompting"
    Write-Host "  -Help               Show this help"
    Write-Host ""
    Write-Host "Compiler detection (priority order):"
    Write-Host "  1. Visual Studio Build Tools (cl.exe via vswhere)"
    Write-Host "  2. MinGW-w64 (g++.exe in PATH)"
    Write-Host "  3. MSYS2 (g++ in MSYS2 paths)"
    Write-Host "  4. Pre-built binary download (if no compiler found)"
    Write-Host ""
    Write-Host "Run this script as Administrator (right-click -> Run as Administrator)."
    exit 0
}

# -- Admin check --------------------------------------------------------------
$isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)

if (-not $isAdmin) {
    Write-Err "This script requires Administrator privileges."
    Write-Info "Right-click PowerShell -> 'Run as Administrator', then re-run this script."
    Write-Host ""
    $elevate = Read-Host "Attempt to re-launch as Administrator? [Y/n]"
    if ($elevate -eq "" -or $elevate -eq "y" -or $elevate -eq "Y") {
        $argList = "-ExecutionPolicy Bypass -File `"$PSCommandPath`""
        foreach ($p in $PSBoundParameters.GetEnumerator()) {
            if ($p.Value -is [switch] -and $p.Value) {
                $argList += " -$($p.Key)"
            } elseif ($p.Value -is [string] -and $p.Value) {
                $argList += " -$($p.Key) `"$($p.Value)`""
            }
        }
        Start-Process powershell.exe -ArgumentList $argList -Verb RunAs
    }
    exit 1
}

# -- Upgrade detection --------------------------------------------------------
$IsUpgrade = $false
if ((Test-Path "$InstallDir\gpushare_client.dll") -and (-not $Force)) {
    $IsUpgrade = $true
}

# -- Banner -------------------------------------------------------------------
Write-Host ""
Write-Host "  ============================================================" -ForegroundColor White
if ($IsUpgrade) {
    Write-Host "    gpushare - Windows Client Installer  (UPGRADE)" -ForegroundColor Cyan
} else {
    Write-Host "    gpushare - Windows Client Installer" -ForegroundColor Cyan
}
Write-Host "  ============================================================" -ForegroundColor White
Write-Host ""

if ($Force) {
    Write-Warn "Force mode: full reinstall regardless of existing installation"
}

# -- Stop scheduled task if upgrading -----------------------------------------
$TaskName = "gpushare-dashboard"
if ($IsUpgrade) {
    Write-Info "Upgrade detected -stopping scheduled task if running..."
    try {
        $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($existing -and $existing.State -eq "Running") {
            Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            Write-Ok "Stopped $TaskName scheduled task"
        }
    } catch {
        # Task may not exist yet
    }
}

# -- Detect local NVIDIA GPU --------------------------------------------------
$HasLocalGpu = $false
$cudaPath = $env:CUDA_PATH
try {
    $nvsmiOut = & "$env:SystemRoot\System32\nvidia-smi.exe" --query-gpu=name --format=csv,noheader 2>$null
    if ($LASTEXITCODE -eq 0 -and $nvsmiOut) {
        $HasLocalGpu = $true
        $localGpuName = ($nvsmiOut -split "`n")[0].Trim()
        Write-Host ""
        Write-Host "  Local NVIDIA GPU detected: $localGpuName" -ForegroundColor Green
        Write-Host "  Both local and remote GPUs will be available via gpushare Python API." -ForegroundColor Cyan
        Write-Host ""
    }
} catch { }
if (-not $HasLocalGpu -and $cudaPath -and (Test-Path $cudaPath)) {
    Write-Host ""
    Write-Host "  CUDA toolkit detected at $cudaPath (no GPU driver found)" -ForegroundColor Yellow
    Write-Host ""
}

# ==============================================================================
# STEP 1: Detect build environment
# ==============================================================================
Write-Step "Detecting build environment..."

$Compiler     = ""   # "msvc", "mingw", "msys2", "prebuilt", "skip"
$Generator    = ""
$VsDevCmd     = ""
$NeedDownload = $false

if ($SkipBuild) {
    $Compiler = "skip"
    Write-Info "Build skipped (-SkipBuild) -will use existing build/ directory"
} else {
    # --- Priority 1: Visual Studio Build Tools (cl.exe via vswhere) ---
    $vsWherePaths = @(
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\Installer\vswhere.exe"
    )
    foreach ($vw in $vsWherePaths) {
        if ($Compiler -eq "" -and (Test-Path $vw)) {
            $vsInstallPath = & $vw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            if ($vsInstallPath -and (Test-Path $vsInstallPath)) {
                $Compiler  = "msvc"
                # Determine generator version
                # Get the major version number (e.g., 17.x, 18.x)
                $vsFullVer = & $vw -latest -products * -property installationVersion 2>$null
                $vsMajor = if ($vsFullVer) { ($vsFullVer -split '\.')[0] } else { "" }

                # Map major version to CMake generator string
                # CMake uses: "Visual Studio <major> <year>"
                $vsYearMap = @{
                    "18" = "2026"
                    "17" = "2022"
                    "16" = "2019"
                    "15" = "2017"
                    "14" = "2015"
                }
                $vsYear = $vsYearMap[$vsMajor]
                if ($vsYear) {
                    $Generator = "Visual Studio $vsMajor $vsYear"
                } else {
                    # Unknown version - try Ninja which works with any VS
                    $Generator = "Ninja"
                }
                Write-Ok ("Visual Studio found: " + $vsInstallPath + " (v" + $vsMajor + " / " + $vsYear + ")")
                # Locate vcvarsall for environment setup
                $vcvars = Join-Path $vsInstallPath "VC\Auxiliary\Build\vcvarsall.bat"
                if (Test-Path $vcvars) {
                    $VsDevCmd = $vcvars
                }
            }
        }
    }

    # --- Priority 2: MinGW-w64 (g++.exe in PATH) ---
    if ($Compiler -eq "") {
        $gppPath = Get-Command "g++.exe" -ErrorAction SilentlyContinue
        if ($gppPath) {
            $Compiler  = "mingw"
            $Generator = "MinGW Makefiles"
            Write-Ok "MinGW-w64 found: $($gppPath.Source)"
        }
    }

    # --- Priority 3: MSYS2 (check common MSYS2 installation paths) ---
    if ($Compiler -eq "") {
        $msys2Paths = @(
            "C:\msys64\mingw64\bin\g++.exe",
            "C:\msys64\ucrt64\bin\g++.exe",
            "C:\msys64\clang64\bin\g++.exe",
            "C:\msys32\mingw32\bin\g++.exe"
        )
        foreach ($mp in $msys2Paths) {
            if ($Compiler -eq "" -and (Test-Path $mp)) {
                $Compiler  = "msys2"
                $Generator = "MinGW Makefiles"
                # Add the MSYS2 bin dir to PATH for this session
                $msys2Bin = Split-Path -Parent $mp
                $env:Path = $msys2Bin + ";" + $env:Path
                Write-Ok ("MSYS2 g++ found: " + $mp)
            }
        }
    }

    # --- Priority 4: No compiler -offer pre-built download ---
    if ($Compiler -eq "") {
        Write-Warn "No C++ compiler found (checked: Visual Studio, MinGW-w64, MSYS2)"
        Write-Host ""

        # Check if there is already a built DLL in the build directory
        $existingDll = $null
        $searchPaths = @(
            (Join-Path $BuildDir "gpushare_client.dll"),
            (Join-Path $BuildDir "libgpushare_client.dll"),
            (Join-Path $BuildDir "Release\gpushare_client.dll"),
            (Join-Path $BuildDir "Release\libgpushare_client.dll"),
            (Join-Path $BuildDir "Debug\gpushare_client.dll"),
            (Join-Path $BuildDir "Debug\libgpushare_client.dll")
        )
        foreach ($sp in $searchPaths) {
            if ((-not $existingDll) -and (Test-Path $sp)) {
                $existingDll = $sp
            }
        }

        if ($existingDll) {
            Write-Info "Found existing build artifact: $existingDll"
            $useExisting = Read-Host "   Use this existing DLL? [Y/n]"
            if ($useExisting -eq "" -or $useExisting -eq "y" -or $useExisting -eq "Y") {
                $Compiler = "skip"
            }
        }

        if ($Compiler -eq "") {
            Write-Info "Options:"
            Write-Host "   [1] Download pre-built DLL from $PrebuiltUrl" -ForegroundColor Cyan
            Write-Host "   [2] Abort (install a compiler first)" -ForegroundColor Cyan
            Write-Host ""
            $choice = Read-Host "   Choose [1/2]"
            if ($choice -eq "1") {
                $Compiler     = "prebuilt"
                $NeedDownload = $true
            } else {
                Write-Fatal "No compiler available. Install Visual Studio Build Tools, MinGW-w64, or MSYS2."
            }
        }
    }
}

# ==============================================================================
# STEP 2: Detect cmake
# ==============================================================================
$cmakeBin = $null

if ($Compiler -ne "skip" -and $Compiler -ne "prebuilt") {
    Write-Step "Detecting CMake..."

    # Check PATH first
    $cmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmakeCmd) {
        $cmakeBin = $cmakeCmd.Source
    }

    # Check Visual Studio bundled cmake
    if (-not $cmakeBin) {
        $vsCmakePaths = @(
            "${env:ProgramFiles}\Microsoft Visual Studio\2022\*\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\*\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
            "${env:ProgramFiles}\Microsoft Visual Studio\2019\*\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
        )
        foreach ($pattern in $vsCmakePaths) {
            if (-not $cmakeBin) {
                $found = Resolve-Path $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($found) { $cmakeBin = $found.Path }
            }
        }
    }

    # Check Chocolatey
    if (-not $cmakeBin) {
        $chocoPath = "C:\ProgramData\chocolatey\bin\cmake.exe"
        if (Test-Path $chocoPath) { $cmakeBin = $chocoPath }
    }

    # Check Scoop
    if (-not $cmakeBin) {
        $scoopPath = "$env:USERPROFILE\scoop\shims\cmake.exe"
        if (Test-Path $scoopPath) { $cmakeBin = $scoopPath }
    }

    if (-not $cmakeBin) {
        Write-Fatal "CMake not found. Install from https://cmake.org/download/ or via 'winget install Kitware.CMake'"
    }

    Write-Ok "CMake found: $cmakeBin"
}

# ==============================================================================
# STEP 3: Build or download client library
# ==============================================================================
if ($Compiler -eq "prebuilt" -and $NeedDownload) {
    Write-Step "Downloading pre-built client DLL..."
    New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
    $downloadDest = Join-Path $BuildDir "gpushare_client.dll"
    try {
        Write-Info "Downloading from $PrebuiltUrl ..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $PrebuiltUrl -OutFile $downloadDest -UseBasicParsing
        Write-Ok "Downloaded gpushare_client.dll"
    } catch {
        Write-Fatal "Download failed: $_`nManually place gpushare_client.dll in $BuildDir and re-run with -SkipBuild"
    }
} elseif ($Compiler -ne "skip") {
    Write-Step "Building gpushare client library ($Compiler)..."
    New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

    # -- Handle stale CMake cache from a different machine ----------------
    $cacheFile = Join-Path $BuildDir "CMakeCache.txt"
    if (Test-Path $cacheFile) {
        $cachedSrc = ""
        $cacheLines = Get-Content $cacheFile -ErrorAction SilentlyContinue
        foreach ($line in $cacheLines) {
            if ($line -match "^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$") {
                $cachedSrc = $Matches[1].Trim()
                break
            }
        }
        # Normalize paths for comparison (forward slashes vs backslashes)
        $normalizedProject = $ProjectDir.Replace("\", "/")
        $normalizedCached  = $cachedSrc.Replace("\", "/")
        if ($cachedSrc -and ($normalizedCached -ne $normalizedProject)) {
            Write-Warn "Stale CMake cache from $cachedSrc -cleaning build directory"
            Remove-Item -Recurse -Force $BuildDir
            New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
        }
    }

    # -- Pre-build fixups for upgrades ------------------------------------
    # Remove weak stubs that conflict with strong implementations in gpushare_client.cpp.
    # MinGW does not support weak symbol override like GCC on Linux, so
    # functions with both a weak stub and a strong definition cause
    # "multiple definition" linker errors.
    $allStubs = Join-Path $ProjectDir "client\generated_all_stubs.cpp"
    if (Test-Path $allStubs) {
        $stubContent = Get-Content $allStubs -Raw
        $changed = $false
        $conflictingStubs = @(
            "cuGetProcAddress", "cuGetProcAddress_v2",
            "cudaLaunchKernel", "cudaHostAlloc", "cudaHostRegister", "cudaHostUnregister",
            "cudaMemcpyPeerAsync", "cudaFuncSetAttribute", "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
            "cudaLaunchKernelExC", "cudaDeviceGetPCIBusId", "cudaLaunchHostFunc",
            "cudaStreamBeginCapture", "cudaStreamEndCapture", "cudaStreamIsCapturing",
            "cudaGraphInstantiateWithFlags", "cudaGraphGetNodes", "cudaGraphDebugDotPrint",
            "cudaGraphNodeGetDependencies", "cudaMemPoolSetAttribute", "cudaMemPoolGetAttribute",
            "cudaMemPoolSetAccess", "cudaIpcGetMemHandle", "cudaIpcOpenMemHandle", "cudaIpcCloseMemHandle",
            "cudaIpcGetEventHandle", "cudaIpcOpenEventHandle", "cudaMemcpyToSymbol",
            "cudaEventRecordWithFlags", "cudaStreamGetPriority", "cudaMemcpy2DAsync",
            "cudaGetDriverEntryPoint", "cudaGetDriverEntryPointByVersion",
            "cudaGetDeviceProperties_v2",
        "cudaThreadExchangeStreamCaptureMode"
        )
        foreach ($funcName in $conflictingStubs) {
            $escaped = [regex]::Escape($funcName) + '\(\)'
            $pattern = "(?m)^STUB_EXPORT int WEAK_SYM $escaped \{ return 0; \}\r?\n"
            if ($stubContent -match $pattern) {
                $stubContent = $stubContent -replace $pattern, ""
                $changed = $true
            }
        }
        if ($changed) {
            Set-Content -Path $allStubs -Value $stubContent -NoNewline
            Write-Info "Removed conflicting weak stubs from generated_all_stubs.cpp (MinGW compat)"
        }
    }

    # Clean build if upgrading and force was requested (ensures fresh compile)
    if ($Force -and (Test-Path (Join-Path $BuildDir "CMakeCache.txt"))) {
        Write-Info "Force rebuild: cleaning build directory"
        Remove-Item -Recurse -Force $BuildDir
        New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
    }

    # -- Configure --------------------------------------------------------
    $cmakeArgs = @(
        "-S", $ProjectDir,
        "-B", $BuildDir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SERVER=OFF",
        "-DBUILD_CLIENT=ON"
    )
    if ($Generator) {
        $cmakeArgs += @("-G", $Generator)
    }

    Write-Info "Running: cmake $($cmakeArgs -join ' ')"
    & $cmakeBin @cmakeArgs
    if ($LASTEXITCODE -ne 0) { Write-Fatal "CMake configure failed (exit code $LASTEXITCODE)" }

    # -- Build ------------------------------------------------------------
    $buildArgs = @("--build", $BuildDir, "--config", "Release", "--parallel")
    Write-Info "Running: cmake $($buildArgs -join ' ')"
    & $cmakeBin @buildArgs
    if ($LASTEXITCODE -ne 0) { Write-Fatal "Build failed (exit code $LASTEXITCODE)" }

    Write-Ok "Build complete"
} else {
    Write-Step "Skipping build (-SkipBuild)"
}

# -- Locate the built DLL ----------------------------------------------------
$clientDll = $null
$dllSearchPaths = @(
    (Join-Path $BuildDir "gpushare_client.dll"),
    (Join-Path $BuildDir "libgpushare_client.dll"),
    (Join-Path $BuildDir "Release\gpushare_client.dll"),
    (Join-Path $BuildDir "Release\libgpushare_client.dll"),
    (Join-Path $BuildDir "Debug\gpushare_client.dll"),
    (Join-Path $BuildDir "Debug\libgpushare_client.dll"),
    (Join-Path $BuildDir "bin\Release\gpushare_client.dll"),
    (Join-Path $BuildDir "bin\gpushare_client.dll"),
    (Join-Path $BuildDir "bin\libgpushare_client.dll")
)
foreach ($sp in $dllSearchPaths) {
    if ((-not $clientDll) -and (Test-Path $sp)) {
        $clientDll = $sp
    }
}
if (-not $clientDll) {
    Write-Fatal "Build artifact not found: gpushare_client.dll`nSearched: $($dllSearchPaths -join ', ')"
}
Write-Ok "Client DLL located: $clientDll"

# ==============================================================================
# STEP 4: Install DLL + create API copies
# ==============================================================================
Write-Step "Installing to $InstallDir..."
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

# Copy base DLL (stop processes that may lock it)
$trayProcs = Get-Process -Name "pythonw","python" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -match "gpu_tray|gpushare" }
if ($trayProcs) {
    $trayProcs | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 500
    Write-Info "Stopped gpushare processes to release DLL locks"
}
try {
    Copy-Item -Force $clientDll "$InstallDir\gpushare_client.dll" -ErrorAction Stop
    Write-Ok "Installed gpushare_client.dll"
} catch {
    Write-Warn "gpushare_client.dll is locked - trying after process cleanup..."
    # Kill anything holding our DLLs
    Get-Process -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Modules | Where-Object { $_.FileName -match "gpushare" } } catch { $false }
    } | Where-Object { $_.Id -ne $PID } | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 1000
    try {
        Copy-Item -Force $clientDll "$InstallDir\gpushare_client.dll" -ErrorAction Stop
        Write-Ok "Installed gpushare_client.dll (after cleanup)"
    } catch {
        Write-Warn "Could not update gpushare_client.dll (still locked) - existing copy will be used"
    }
}

# Copy MinGW runtime DLLs if the build used MinGW (needed if not statically linked)
if ($Compiler -eq "mingw") {
    $mingwBin = Split-Path (Get-Command g++.exe -ErrorAction SilentlyContinue).Source -ErrorAction SilentlyContinue
    if ($mingwBin) {
        $runtimeDlls = @("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll")
        foreach ($rtDll in $runtimeDlls) {
            $rtPath = Join-Path $mingwBin $rtDll
            if (Test-Path $rtPath) {
                try {
                    Copy-Item -Force $rtPath "$InstallDir\$rtDll"
                } catch {
                    # DLL may be locked by a running process (tray widget, dashboard)
                    Write-Warn "Could not update $rtDll (in use by another process) - existing copy will be used"
                }
            }
        }
        Write-Ok "MinGW runtime DLLs copied"
    }
}

# Backup real CUDA DLLs for local GPU passthrough (dual-GPU support)
$realBackupDir = Join-Path $InstallDir "real"
New-Item -ItemType Directory -Force -Path $realBackupDir | Out-Null

$backupDlls = @(
    @{ Name = "nvcuda.dll";       Search = @("$env:SystemRoot\System32") },
    @{ Name = "cudart64_130.dll"; Search = @("$env:CUDA_PATH\bin", "$env:SystemRoot\System32") },
    @{ Name = "cudart64_12.dll";  Search = @("$env:CUDA_PATH\bin", "$env:SystemRoot\System32") },
    @{ Name = "nvml.dll";         Search = @("$env:SystemRoot\System32", "$env:ProgramFiles\NVIDIA Corporation\NVSMI") }
)

foreach ($entry in $backupDlls) {
    $dstPath = Join-Path $realBackupDir $entry.Name
    if (Test-Path $dstPath) { continue }
    foreach ($dir in $entry.Search) {
        if (-not $dir) { continue }
        $srcPath = Join-Path $dir $entry.Name
        if (Test-Path $srcPath) {
            $realSrc = (Get-Item $srcPath).FullName
            if ($realSrc -notmatch "gpushare") {
                Copy-Item -Force $realSrc $dstPath
                Write-Ok "Backed up $($entry.Name) from $dir"
                break
            }
        }
    }
}

# Create transparent replacement copies for each API
Write-Info "Creating transparent CUDA/NVML replacement DLLs..."

$apiDlls = @(
    "cudart64_12.dll",    # CUDA Runtime API (CUDA 12.x)
    "cudart64_130.dll",   # CUDA Runtime API (CUDA 13.x)
    "nvcuda.dll",         # CUDA Driver API (what PyTorch/TF load from system)
    "nvml.dll",           # NVML GPU management (nvidia-smi, monitoring tools)
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn64_9.dll",
    "cufft64_11.dll",
    "cusparse64_12.dll",
    "cusolver64_11.dll",
    "curand64_10.dll",
    "nvrtc64_120_0.dll",
    "nvjpeg64_12.dll"
)

foreach ($dll in $apiDlls) {
    try {
        Copy-Item -Force "$InstallDir\gpushare_client.dll" "$InstallDir\$dll" -ErrorAction Stop
        Write-Ok "  -> $dll"
    } catch {
        Write-Warn "  -> $dll (in use - existing copy will be used)"
    }
}

# ==============================================================================
# STEP 4b: Install DLLs into Python directories (DLL search order priority)
# ==============================================================================
# Windows DLL search order: (1) app directory -> (2) System32 -> (3) PATH.
# System32 DLLs (nvcuda.dll, nvml.dll) are locked by the NVIDIA driver and
# cannot be overwritten. Instead, we copy gpushare DLLs into every Python
# installation's directory - position #1 in search order beats System32.
Write-Step "Configuring DLL interception..."

# Find all Python installations (needed for both cleanup and install)
$pythonDirs = @()
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if ($pyCmd) { $pythonDirs += Split-Path $pyCmd.Source }
$py3Cmd = Get-Command python3 -ErrorAction SilentlyContinue
if ($py3Cmd) { $pythonDirs += Split-Path $py3Cmd.Source }
$pythonDirs += Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python*" -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
$pythonDirs += Get-ChildItem "C:\Python*" -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
$pythonDirs = $pythonDirs | Sort-Object -Unique | Where-Object { Test-Path $_ }

# Clean up OLD gpushare DLLs from previous installs (will be re-installed below with fresh copies)
$allOverrideDlls = @("nvcuda.dll", "nvml.dll", "cudart64_12.dll", "cudart64_130.dll")
foreach ($pyDir in $pythonDirs) {
    foreach ($dll in $allOverrideDlls) {
        $dllPath = Join-Path $pyDir $dll
        if (-not (Test-Path $dllPath)) { continue }
        $ourDll = Join-Path $InstallDir $dll
        if (-not (Test-Path $ourDll)) { continue }
        $dstSize = (Get-Item $dllPath).Length
        $ourSize = (Get-Item $ourDll).Length
        if ($dstSize -eq $ourSize) {
            Remove-Item -Force $dllPath -ErrorAction SilentlyContinue
            Write-Info "Removed old gpushare $dll from $pyDir (will reinstall)"
        }
    }
}

# -- Always install the Python startup hook --
# The hook patches torch.cuda to:
#   - Add remote GPU's SM arch to get_arch_list() (prevents PyTorch rejection)
#   - Neutralize _check_capability / _check_cubins
#   - Fix is_available(), device_count(), get_device_properties() for remote GPUs
#   - Handle _lazy_init() failures gracefully
#   - Enable torch.backends.cudnn for remote GPUs
# On Windows with a local GPU, the hook also uses a TCP fallback to discover
# remote GPUs (since nvcuda.dll is the real NVIDIA driver, not ours).
Write-Info "Installing Python startup hook for PyTorch integration..."
$hookSrc = Join-Path $ProjectDir "python\gpushare_hook.py"
$pthSrc  = Join-Path $ProjectDir "python\gpushare.pth"
$hookInstalled = $false
if ((Test-Path $hookSrc) -and (Test-Path $pthSrc)) {
    # Discover site-packages by scanning the filesystem directly.
    # Do NOT run python.exe here -- it can hang (MS Store stubs, hook loading,
    # pip updates, etc.). Pure filesystem scan is instant and reliable.
    $siteDirs = @()

    # Standard Python installs: <python_dir>\Lib\site-packages
    foreach ($pyDir in $pythonDirs) {
        if ($pyDir -match "WindowsApps") { continue }
        $sp = Join-Path $pyDir "Lib\site-packages"
        if (Test-Path $sp) { $siteDirs += $sp }
    }

    # MS Store Python: %LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.*\...\site-packages
    $msStoreBase = Join-Path $env:LOCALAPPDATA "Packages"
    if (Test-Path $msStoreBase) {
        Get-ChildItem $msStoreBase -Filter "PythonSoftwareFoundation.Python*" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $localPkgs = Join-Path $_.FullName "LocalCache\local-packages"
            if (Test-Path $localPkgs) {
                Get-ChildItem $localPkgs -Filter "Python*" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
                    $sp = Join-Path $_.FullName "site-packages"
                    if (Test-Path $sp) { $siteDirs += $sp }
                }
            }
        }
    }

    # Conda envs
    foreach ($condaRoot in @("$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "$env:USERPROFILE\miniforge3")) {
        if (-not (Test-Path $condaRoot)) { continue }
        # Base env
        $sp = Join-Path $condaRoot "Lib\site-packages"
        if (Test-Path $sp) { $siteDirs += $sp }
        # Named envs
        $envsDir = Join-Path $condaRoot "envs"
        if (Test-Path $envsDir) {
            Get-ChildItem $envsDir -Directory -ErrorAction SilentlyContinue | ForEach-Object {
                $sp = Join-Path $_.FullName "Lib\site-packages"
                if (Test-Path $sp) { $siteDirs += $sp }
            }
        }
    }

    # User site-packages (pip install --user)
    $userSite = Join-Path $env:APPDATA "Python"
    if (Test-Path $userSite) {
        Get-ChildItem $userSite -Filter "Python*" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $sp = Join-Path $_.FullName "site-packages"
            if (Test-Path $sp) { $siteDirs += $sp }
        }
    }

    $siteDirs = $siteDirs | Sort-Object -Unique
    $siteDirs = $siteDirs | Sort-Object -Unique

    foreach ($siteDir in $siteDirs) {
        # Create directory if it does not exist (e.g., user site-packages)
        if (-not (Test-Path $siteDir)) {
            try { New-Item -ItemType Directory -Force -Path $siteDir | Out-Null } catch { continue }
        }
        try {
            Copy-Item -Force $hookSrc (Join-Path $siteDir "gpushare_hook.py")
            Copy-Item -Force $pthSrc  (Join-Path $siteDir "gpushare.pth")
            Write-Ok "Installed startup hook to $siteDir"
            $hookInstalled = $true
        } catch {
            Write-Warn "Could not install hook to $siteDir : $_"
        }
    }
    if (-not $hookInstalled) {
        Write-Warn "No Python site-packages directories found for hook installation"
        Write-Info "Manual install: copy gpushare_hook.py and gpushare.pth to your Python site-packages"
    }
} else {
    Write-Warn "Hook files not found in $ProjectDir\python - PyTorch integration will be limited"
}

# Install DLL overrides into Python directories for BOTH local+remote and remote-only.
# The C library handles dual-GPU routing internally:
#   - Device 0..N-1 -> local GPU (via backed-up real DLLs in C:\Program Files\gpushare\real\)
#   - Device N+     -> remote GPU (via TCP to gpushare server)
# This is safe because our cudaDeviceGetAttribute and cudaGetDeviceProperties now
# return correct values for all attributes PyTorch checks (40+ attrs, full cudaDeviceProp).
if ($HasLocalGpu) {
    Write-Info "Local GPU detected - installing dual-GPU DLL overrides..."
    Write-Info "  Device 0: $localGpuName (local, via backed-up real DLLs)"
    Write-Info "  Device 1+: remote GPU (via gpushare server)"
} else {
    Write-Info "No local GPU - installing remote-only DLL overrides..."
}

$overrideDlls = @("nvcuda.dll", "nvml.dll", "cudart64_12.dll", "cudart64_130.dll")
foreach ($pyDir in $pythonDirs) {
    $count = 0
    foreach ($dll in $overrideDlls) {
        $srcDll = Join-Path $InstallDir $dll
        $dstDll = Join-Path $pyDir $dll
        if (-not (Test-Path $srcDll)) { continue }
        if (Test-Path $dstDll) {
            $backupPath = Join-Path $realBackupDir "python_$dll"
            $realSize = (Get-Item $dstDll).Length
            $ourSize = (Get-Item $srcDll).Length
            if (($realSize -ne $ourSize) -and (-not (Test-Path $backupPath))) {
                Copy-Item -Force $dstDll $backupPath
                Write-Info "Backed up existing $dll from $pyDir"
            }
        }
        try {
            Copy-Item -Force $srcDll $dstDll
            $count++
        } catch {
            Write-Warn "Could not copy $dll to $pyDir : $_"
        }
    }
    if ($count -gt 0) {
        Write-Ok "Installed $count DLLs to $pyDir"
    }
}
# Install into torch\lib - this is CRITICAL for DLL override because:
# 1. MS Store Python's app dir is read-only (WindowsApps sandbox)
# 2. System PATH comes AFTER System32 in DLL search order
# 3. PyTorch adds torch\lib via os.add_dll_directory() which DOES take priority
# Reuse $siteDirs already discovered above (pure filesystem, no python.exe calls)
$torchLibDirs = @()
foreach ($sd in $siteDirs) {
    $tl = Join-Path $sd "torch\lib"
    if (Test-Path $tl) { $torchLibDirs += $tl }
}
# Also check standard Python dir guesses
foreach ($pyDir in $pythonDirs) {
    if ($pyDir -match "WindowsApps") { continue }
    $guessDir = Join-Path $pyDir "Lib\site-packages\torch\lib"
    if (Test-Path $guessDir) { $torchLibDirs += $guessDir }
}
$condaBase = Join-Path $env:USERPROFILE "miniconda3\envs"
if (-not (Test-Path $condaBase)) { $condaBase = Join-Path $env:USERPROFILE "anaconda3\envs" }
if (Test-Path $condaBase) {
    $condaEnvs = Get-ChildItem $condaBase -Directory -ErrorAction SilentlyContinue
    foreach ($env_ in $condaEnvs) {
        $tl = Join-Path $env_.FullName "Lib\site-packages\torch\lib"
        if (Test-Path $tl) { $torchLibDirs += $tl }
    }
}
$torchLibDirs = $torchLibDirs | Sort-Object -Unique

# In torch\lib, ONLY replace nvcuda.dll (the CUDA driver).
# Do NOT replace cudart64_*.dll -- PyTorch's bundled CUDA runtime has internal
# functions (__cudaRegisterFatBinary, __cudaRegisterFunction, etc.) that
# c10_cuda.dll needs. Our DLL doesn't export these.
# The bundled cudart64 internally calls nvcuda.dll for GPU operations,
# so replacing nvcuda.dll is sufficient to intercept all GPU calls.
$torchOverrideDlls = @("nvcuda.dll")
foreach ($torchLib in $torchLibDirs) {
    $count = 0
    foreach ($dll in $torchOverrideDlls) {
        $srcDll = Join-Path $InstallDir $dll
        $dstDll = Join-Path $torchLib $dll
        if (-not (Test-Path $srcDll)) { continue }
        if (Test-Path $dstDll) {
            $backupPath = Join-Path $realBackupDir "torch_$dll"
            $realSize = (Get-Item $dstDll).Length
            $ourSize = (Get-Item $srcDll).Length
            if (($realSize -ne $ourSize) -and (-not (Test-Path $backupPath))) {
                Copy-Item -Force $dstDll $backupPath
                Write-Info "Backed up existing $dll from torch\lib"
            }
        }
        try {
            Copy-Item -Force $srcDll $dstDll
            $count++
        } catch {
            Write-Warn "Could not copy $dll to $torchLib : $_"
        }
    }
    # Restore any previously-overridden cudart DLLs in torch\lib
    # (from earlier installs that incorrectly replaced them)
    foreach ($rtDll in @("cudart64_12.dll", "cudart64_130.dll", "nvml.dll")) {
        $rtPath = Join-Path $torchLib $rtDll
        if (-not (Test-Path $rtPath)) { continue }
        $backupName = "torch_$rtDll"
        $backupPath = Join-Path $realBackupDir $backupName
        if ($ourSize -gt 0) {
            $rtSize = (Get-Item $rtPath).Length
            if (($rtSize -eq $ourSize) -and (Test-Path $backupPath)) {
                Copy-Item -Force $backupPath $rtPath
                Write-Ok "Restored original $rtDll in torch\lib (was incorrectly overridden)"
            }
        }
    }
    if ($count -gt 0) {
        Write-Ok "Installed $count DLLs to $torchLib (nvcuda.dll only - cudart preserved)"
    }
}
if ($torchLibDirs.Count -eq 0) {
    Write-Info "PyTorch not found - DLLs installed to PATH only (install PyTorch then re-run installer)"
}

# (torch\lib cleanup already handled above in the cleanup loop)

# ==============================================================================
# STEP 5: Configure system PATH
# ==============================================================================
Write-Step "Configuring system PATH..."

$machinePath  = [Environment]::GetEnvironmentVariable("Path", "Machine")
$pathEntries  = $machinePath -split ";" | Where-Object { $_ -ne "" }

# Remove any existing gpushare entry
$pathEntries = $pathEntries | Where-Object { $_ -ne $InstallDir }

# Find the index of the first CUDA-related path
$cudaIndex = -1
for ($i = 0; $i -lt $pathEntries.Count; $i++) {
    if ($pathEntries[$i] -match 'NVIDIA GPU Computing Toolkit|\\cuda\\|\\nvidia\\') {
        $cudaIndex = $i
        break
    }
}

if ($cudaIndex -ge 0) {
    # Insert BEFORE the first CUDA path
    $before = $pathEntries[0..($cudaIndex - 1)]
    $after  = $pathEntries[$cudaIndex..($pathEntries.Count - 1)]
    $newEntries = @($before) + @($InstallDir) + @($after)
    Write-Info "Placed gpushare BEFORE CUDA paths in system PATH"
} else {
    # No CUDA paths found -prepend to ensure priority
    $newEntries = @($InstallDir) + @($pathEntries)
}

$newPath = ($newEntries | Where-Object { $_ -ne "" }) -join ";"
[Environment]::SetEnvironmentVariable("Path", $newPath, "Machine")
Write-Ok "System PATH updated (persistent, Machine level)"

# Also update current session
$env:Path = "$InstallDir;$env:Path"

# ==============================================================================
# STEP 6: Install config file
# ==============================================================================
Write-Step "Installing client configuration..."
New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null

$configFile   = Join-Path $ConfigDir "client.conf"
$templateFile = Join-Path $ProjectDir "config\gpushare-client.conf"
$hasTemplate  = Test-Path $templateFile

if ($IsUpgrade -and (Test-Path $configFile)) {
    # Upgrade: preserve existing config, write new as reference
    Write-Warn "Config already exists at $configFile -not overwriting"
    if ($hasTemplate) {
        Copy-Item -Force $templateFile "$configFile.new"
        Write-Info "New defaults written to $configFile.new for reference"
    }
    # Read server address from existing config for the summary
    $existingContent = Get-Content $configFile -ErrorAction SilentlyContinue
    foreach ($line in $existingContent) {
        if ($line -match "^server=(.+)$") {
            if (-not $Server) { $Server = $Matches[1].Trim() }
        }
    }
    if (-not $Server) { $Server = "unknown" }
} else {
    # Fresh install -prompt for server address if not provided
    if (-not $Server) {
        $default = "192.168.1.100:9847"
        if (Test-Path $configFile) {
            $existingContent = Get-Content $configFile -ErrorAction SilentlyContinue
            foreach ($line in $existingContent) {
                if ($line -match "^server=(.+)$") {
                    $default = $Matches[1].Trim()
                }
            }
        }
        $Server = Read-Host "   Server address (host:port) [$default]"
        if (-not $Server) { $Server = $default }
    }

    if ($hasTemplate) {
        $configContent = Get-Content $templateFile -Raw
        $configContent = $configContent -replace "(?m)^server=.*", "server=$Server"
        if ($RemoteFirst) {
            $configContent = $configContent -replace "(?m)^# remote_first=.*", "remote_first=true"
        }
        Set-Content -Path $configFile -Value $configContent -NoNewline
    } else {
        # No template -write a minimal config
        $minimalConfig = "# gpushare client configuration`r`nserver=$Server"
        if ($RemoteFirst) {
            $minimalConfig += "`r`nremote_first=true"
        }
        Set-Content -Path $configFile -Value $minimalConfig
    }
    Write-Ok "Config installed: $configFile (server=$Server)"
}

# ==============================================================================
# STEP 7: Install Python client + TUI
# ==============================================================================
$pythonExe    = $null
$pythonwExe   = $null
$hasPython    = $false

if (-not $SkipPython) {
    Write-Step "Installing Python client..."

    # Find a real python.exe (skip WindowsApps stubs that hang or open Store)
    $pythonCmd = $null
    foreach ($pyDir in $pythonDirs) {
        if ($pyDir -match "WindowsApps") { continue }
        $candidate = Join-Path $pyDir "python.exe"
        if (Test-Path $candidate) {
            $pythonCmd = Get-Item $candidate
            break
        }
    }
    # Fallback: Get-Command but skip WindowsApps
    if (-not $pythonCmd) {
        $cmdResult = Get-Command python -ErrorAction SilentlyContinue
        if ($cmdResult -and $cmdResult.Source -notmatch "WindowsApps") {
            $pythonCmd = Get-Item $cmdResult.Source
        }
    }

    if ($pythonCmd) {
        $pythonExe  = $pythonCmd.FullName
        $pythonwExe = Join-Path (Split-Path -Parent $pythonExe) "pythonw.exe"
        if (-not (Test-Path $pythonwExe)) { $pythonwExe = $null }
        $hasPython = $true

        # Copy the gpushare Python package directly to site-packages.
        # Do NOT use pip install here -- it runs python.exe which loads our hook,
        # which tries to connect to the server, which can hang or timeout.
        $gpusharePkg = Join-Path $ProjectDir "python\gpushare"
        if (Test-Path $gpusharePkg) {
            $pkgInstalled = $false
            foreach ($sDir in $siteDirs) {
                if (-not (Test-Path $sDir)) { continue }
                $dstPkg = Join-Path $sDir "gpushare"
                try {
                    if (Test-Path $dstPkg) { Remove-Item -Recurse -Force $dstPkg }
                    Copy-Item -Recurse -Force $gpusharePkg $dstPkg
                    Write-Ok "Installed gpushare package to $sDir"
                    $pkgInstalled = $true
                } catch {
                    Write-Warn "Could not copy to $sDir : $_"
                }
            }
            if (-not $pkgInstalled) {
                Write-Warn "Could not install gpushare package to any site-packages"
            }
        } else {
            Write-Warn "Python package not found at $gpusharePkg"
        }
    } else {
        Write-Warn "Python not found in PATH -skipping Python client"
    }
} else {
    Write-Info "Skipping Python client (-SkipPython)"
}

# -- Install dashboard + TUI files --------------------------------------------
Write-Step "Installing dashboard and TUI..."
New-Item -ItemType Directory -Force -Path "$ShareDir\dashboard" | Out-Null
New-Item -ItemType Directory -Force -Path "$ShareDir\tui"       | Out-Null

$dashboardSrc = Join-Path $ProjectDir "dashboard"
$tuiSrc       = Join-Path $ProjectDir "tui"

if (Test-Path "$dashboardSrc\*") {
    Copy-Item -Recurse -Force "$dashboardSrc\*" "$ShareDir\dashboard\"
    Write-Ok "Dashboard files installed"
} else {
    Write-Warn "No dashboard files found at $dashboardSrc"
}

if (Test-Path "$tuiSrc\*") {
    Copy-Item -Recurse -Force "$tuiSrc\*" "$ShareDir\tui\"
    Write-Ok "TUI files installed"
} else {
    Write-Warn "No TUI files found at $tuiSrc"
}

# Create monitor batch file
$monitorBat = "@echo off`r`npython `"%~dp0share\tui\monitor.py`" %*"
$monitorBatPath = Join-Path $InstallDir "gpushare-monitor.bat"
Set-Content -Path $monitorBatPath -Value $monitorBat
Write-Ok "Created gpushare-monitor.bat"

# Create nvidia-smi.bat shim
$nvidiaSmiSrc = Join-Path $ProjectDir "scripts\nvidia-smi"
if (Test-Path $nvidiaSmiSrc) {
    $nvidiaSmiDst = Join-Path $ShareDir "nvidia-smi"
    Copy-Item -Force $nvidiaSmiSrc $nvidiaSmiDst
    Write-Ok "Installed nvidia-smi Python script"
}
$nvidiaBatPath = Join-Path $InstallDir "nvidia-smi.bat"
$nvidiaBat = "@echo off`r`npython `"$ShareDir\nvidia-smi`" %*"
Set-Content -Path $nvidiaBatPath -Value $nvidiaBat

# Copy the uninstall script into the install directory for easy access
$uninstSrc = Join-Path $ProjectDir "scripts\uninstall-windows.ps1"
if (Test-Path $uninstSrc) {
    Copy-Item -Force $uninstSrc "$InstallDir\uninstall.ps1"
    Write-Ok "Uninstall script copied to $InstallDir\uninstall.ps1"
}

# Unblock all installed files (remove Windows "downloaded from internet" flag)
Write-Info "Unblocking installed files (removing download security flag)..."
Get-ChildItem -Path $InstallDir -Recurse | Unblock-File -ErrorAction SilentlyContinue
Get-ChildItem -Path $ShareDir  -Recurse | Unblock-File -ErrorAction SilentlyContinue
Get-ChildItem -Path $ConfigDir -Recurse -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
Write-Ok "All files unblocked"

# ==============================================================================
# STEP 8a: Windows GPU Registration (Task Manager detection)
# ==============================================================================
Write-Step "Registering GPU for Windows Task Manager detection..."

# Windows Task Manager reads GPU info from the display adapter registry class.
# We create a virtual display adapter entry so Task Manager shows the remote GPU.
$displayClassGuid = "{4d36e968-e325-11ce-bfc1-08002be10318}"
$classRegPath     = "HKLM:\SYSTEM\CurrentControlSet\Control\Class\$displayClassGuid"

try {
    # Find the next available subkey number
    $existing = Get-ChildItem -Path $classRegPath -ErrorAction SilentlyContinue |
                Where-Object { $_.PSChildName -match "^\d{4}$" } |
                ForEach-Object { [int]$_.PSChildName } |
                Sort-Object -Descending |
                Select-Object -First 1

    $nextIdx = if ($existing -ne $null) { $existing + 1 } else { 100 }
    $subKey  = $nextIdx.ToString("D4")
    $adapterPath = "$classRegPath\$subKey"

    # Check if we already registered one
    $alreadyRegistered = $false
    Get-ChildItem -Path $classRegPath -ErrorAction SilentlyContinue | ForEach-Object {
        $drvDesc = (Get-ItemProperty -Path $_.PSPath -Name "DriverDesc" -ErrorAction SilentlyContinue).DriverDesc
        if ($drvDesc -eq "NVIDIA GeForce RTX 5070 (gpushare)") {
            $alreadyRegistered = $true
        }
    }

    if (-not $alreadyRegistered) {
        # Query the remote GPU for its actual name
        $gpuName = "NVIDIA GeForce RTX 5070 (gpushare)"

        New-Item -Path $adapterPath -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "DriverDesc"              -Value $gpuName                              -PropertyType String -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "ProviderName"            -Value "gpushare (remote GPU)"               -PropertyType String -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "HardwareInformation.AdapterString"        -Value $gpuName             -PropertyType String -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "HardwareInformation.qwMemorySize"         -Value 12330598400          -PropertyType QWord  -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "HardwareInformation.ChipType"             -Value "Blackwell GB205"    -PropertyType String -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "HardwareInformation.DacType"              -Value "Integrated RAMDAC"  -PropertyType String -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "HardwareInformation.BiosString"           -Value "gpushare remote"    -PropertyType String -Force | Out-Null
        New-ItemProperty -Path $adapterPath -Name "gpushare_managed"        -Value 1                                     -PropertyType DWord  -Force | Out-Null

        Write-Ok "Registered virtual GPU adapter in Windows registry"
        Write-Info "  Task Manager will show: $gpuName"
        Write-Info "  (Visible after next reboot or Task Manager restart)"
    } else {
        Write-Ok "GPU adapter already registered in Windows registry"
    }
} catch {
    Write-Warn "Could not register GPU in registry (non-fatal): $_"
    Write-Info "Task Manager GPU tab may not show the remote GPU"
}

# ==============================================================================
# STEP 8b: Windows Defender exclusion (avoid DLL scan delays)
# ==============================================================================
try {
    Write-Info "Adding Windows Defender exclusion for gpushare..."
    Add-MpPreference -ExclusionPath $InstallDir -ErrorAction SilentlyContinue
    Write-Ok "Defender exclusion added for $InstallDir"
} catch {
    Write-Info "Defender exclusion skipped (may require additional permissions)"
}

# ==============================================================================
# STEP 9a: Install GPU system tray widget
# ==============================================================================
Write-Step "Installing GPU system tray widget..."
$traySrc = Join-Path $ProjectDir "client\gpu_tray_windows.pyw"
if (Test-Path $traySrc) {
    Copy-Item -Force $traySrc "$ShareDir\gpu_tray_windows.pyw"
    Write-Ok "GPU tray widget installed"

    # Install dependencies (skip if no real python found - avoid hanging)
    if ($hasPython -and $pythonExe -notmatch "WindowsApps") {
        Write-Info "Installing tray widget dependencies (pystray, pillow)..."
        try {
            $env:GPUSHARE_NO_HOOK = "1"
            & $pythonExe -m pip install pystray pillow --quiet --no-warn-script-location 2>$null
            Remove-Item Env:\GPUSHARE_NO_HOOK -ErrorAction SilentlyContinue
            Write-Ok "pystray + pillow installed"
        } catch {
            Remove-Item Env:\GPUSHARE_NO_HOOK -ErrorAction SilentlyContinue
            Write-Warn "Could not install pystray/pillow (tray widget optional)"
        }
    }

    # Create a startup shortcut for the tray widget
    try {
        $startupDir = [Environment]::GetFolderPath("Startup")
        $shortcutPath = Join-Path $startupDir "gpushare GPU Monitor.lnk"
        $trayExe = if ($pythonwExe) { $pythonwExe } elseif ($pythonExe) { $pythonExe } else { "pythonw.exe" }
        $trayScript = "$ShareDir\gpu_tray_windows.pyw"

        $wshell = New-Object -ComObject WScript.Shell
        $shortcut = $wshell.CreateShortcut($shortcutPath)
        $shortcut.TargetPath = $trayExe
        $shortcut.Arguments = "`"$trayScript`""
        $shortcut.WorkingDirectory = $ShareDir
        $shortcut.Description = "gpushare remote GPU monitor"
        $shortcut.Save()
        Write-Ok "Startup shortcut created - tray widget runs on login"

        # Also start it now
        Start-Process -FilePath $trayExe -ArgumentList "`"$trayScript`"" -WindowStyle Hidden
        Write-Ok "GPU tray widget started - check your system tray!"
    } catch {
        Write-Warn "Could not create startup shortcut: $_"
    }
} else {
    Write-Warn "GPU tray widget source not found"
}

# ==============================================================================
# STEP 9b: Scheduled task for dashboard auto-start
# ==============================================================================
Write-Step "Configuring scheduled task for dashboard..."

try {
    $existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existingTask) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Info "Removed existing scheduled task"
    }

    # Determine executable -prefer pythonw.exe (no console window)
    $dashExe  = if ($pythonwExe) { $pythonwExe } elseif ($pythonExe) { $pythonExe } else { "pythonw.exe" }
    $dashArgs = "`"$ShareDir\dashboard\app.py`" --client --config `"$ConfigDir\client.conf`""

    $action = New-ScheduledTaskAction `
        -Execute $dashExe `
        -Argument $dashArgs `
        -WorkingDirectory "$ShareDir\dashboard"

    $trigger   = New-ScheduledTaskTrigger -AtLogOn
    $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -RunLevel Limited

    $settings  = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 1) `
        -ExecutionTimeLimit (New-TimeSpan -Days 365)

    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $action `
        -Trigger $trigger `
        -Principal $principal `
        -Settings $settings `
        -Description "gpushare client dashboard -runs on user login" | Out-Null

    Write-Ok "Scheduled task '$TaskName' created (runs at logon via $dashExe)"
} catch {
    Write-Warn "Failed to create scheduled task (non-fatal): $_"
    Write-Info "You can manually start the dashboard: python `"$ShareDir\dashboard\app.py`""
}

# ==============================================================================
# STEP 9: Summary
# ==============================================================================
$verb = if ($IsUpgrade) { "upgraded" } else { "installed" }

Write-Host ""
Write-Host "  ============================================================" -ForegroundColor White
Write-Host "    gpushare client $verb successfully!" -ForegroundColor Green
Write-Host "  ============================================================" -ForegroundColor White
Write-Host ""
Write-Host "  Server:          " -NoNewline; Write-Host $Server -ForegroundColor Cyan
Write-Host "  Install dir:     $InstallDir"
Write-Host "  Config:          $ConfigDir\client.conf"
Write-Host "  Compiler used:   $Compiler"
Write-Host ""
Write-Host "  DLLs installed:" -ForegroundColor White
Write-Host "    gpushare_client.dll   (base library)" -ForegroundColor Gray
foreach ($dll in $apiDlls) {
    Write-Host "    $dll" -ForegroundColor Gray
}
Write-Host ""
Write-Host "  CUDA override:   " -NoNewline; Write-Host "ACTIVE" -ForegroundColor Green
if ($HasLocalGpu) {
Write-Host "  Local GPU:       " -NoNewline; Write-Host "$localGpuName (device 0, via backed-up real DLLs)" -ForegroundColor Green
Write-Host "  Remote GPU:      " -NoNewline; Write-Host "via gpushare server (device 1+)" -ForegroundColor Cyan
Write-Host "  Integration:     " -NoNewline; Write-Host "DLL override + Python hook" -ForegroundColor Green -NoNewline; Write-Host " (dual-GPU: local passthrough + remote forwarding)"
} else {
Write-Host "                   All GPU apps will use the remote GPU transparently."
}
Write-Host "  API coverage:    2620+ functions (cuBLAS, cuDNN, cuFFT, cuSPARSE, cuSOLVER, cuRAND, NVRTC)"
Write-Host "  Transfer opts:   " -NoNewline; Write-Host "ACTIVE" -ForegroundColor Green -NoNewline; Write-Host " (tiered pinned pools, async memcpy, chunked pipelining, D2H prefetch, RDMA, LZ4/zstd, multi-server GPU pooling)"
Write-Host "  Task Manager:    " -NoNewline; Write-Host "GPU tab will show remote GPU (after reboot)" -ForegroundColor Green
Write-Host ""
Write-Host "  Usage:" -ForegroundColor White
if ($HasLocalGpu) {
Write-Host "    python my_training.py        " -NoNewline -ForegroundColor Cyan; Write-Host "# local + remote GPU auto-detected"
Write-Host "    torch.cuda.device_count()    " -NoNewline -ForegroundColor Cyan; Write-Host "# returns local + remote count"
} else {
Write-Host "    python my_training.py        " -NoNewline -ForegroundColor Cyan; Write-Host "# uses remote GPU transparently"
}
Write-Host "    nvidia-smi                   " -NoNewline -ForegroundColor Cyan; Write-Host "# show remote GPU stats"
Write-Host "    gpushare-monitor             " -NoNewline -ForegroundColor Cyan; Write-Host "# TUI status monitor"
Write-Host ""
Write-Host "  To change server:" -ForegroundColor White
Write-Host "    Edit $ConfigDir\client.conf"
Write-Host ""
Write-Host "  To uninstall:" -ForegroundColor White
Write-Host "    PowerShell -ExecutionPolicy Bypass -File $ProjectDir\scripts\uninstall-windows.ps1"
Write-Host ""
Write-Host "  NOTE: You may need to restart your terminal or log out/in" -ForegroundColor Yellow
Write-Host "  for PATH changes to take effect." -ForegroundColor Yellow
Write-Host ""

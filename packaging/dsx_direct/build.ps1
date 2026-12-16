param([string]$Python = 'python', [string]$Output)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (!$Output) { $Output = Join-Path $root ('build\dsx-direct-' + (Get-Date -Format 'yyyyMMddHHmmss')) }
if (Test-Path $Output) { throw 'Select a new output directory' }
$out = (New-Item -ItemType Directory -Path $Output).FullName
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
function Assert-ExitCode([string]$step) { if ($LASTEXITCODE -ne 0) { throw "$step exit $LASTEXITCODE" } }
Push-Location (Join-Path $root 'native\dsx_direct')
try {
    $refs = @('/r:System.Configuration.dll', '/r:System.ServiceProcess.dll')
    & $csc /codepage:65001 /nologo /platform:x64 @refs /r:System.Web.Extensions.dll "/out:$out\DsxDirectHost.exe" *.cs
    Assert-ExitCode 'Device host'
    foreach ($bits in @('64','32')) {
        $arch = if ($bits -eq '64') { 'x64' } else { 'x86' }
        $helper = "$out\DsxConfig$bits.exe"
        & $csc /codepage:65001 /nologo "/platform:$arch" @refs "/out:$helper" MechanicalConfiguration.cs MechanicalDatabase.cs MechanicalObservation.cs MechanicalOptical.cs support\Config32.cs
        Assert-ExitCode 'Station configuration helper'
        Copy-Item "$PSScriptRoot\DsxConfig32.exe.config" "$helper.config"
        & $helper --check-architecture
        Assert-ExitCode 'Station configuration bitness'
        & $csc /codepage:65001 /nologo "/platform:$arch" @refs /main:DsxDirect.ConfigDomainCheck "/out:$out\ConfigDomainCheck$bits.exe" MechanicalConfiguration.cs MechanicalDatabase.cs MechanicalObservation.cs MechanicalOptical.cs support\Config32.cs tests\ConfigDomainCheck.cs
        Assert-ExitCode 'Build isolated configuration check'
        & "$out\ConfigDomainCheck$bits.exe"
        Assert-ExitCode 'Isolated configuration check'
    }
    & $csc /codepage:65001 /nologo /platform:x64 "/out:$out\CameraCheck.exe" Camera*.cs tests\CameraCheck.cs
    Assert-ExitCode 'Build camera test'
    & "$out\CameraCheck.exe"
    Assert-ExitCode 'Camera tests'
    $motionFiles = @(Get-ChildItem -File -Path 'Motion*.cs','Mechanical*.cs' | ForEach-Object { $_.FullName })
    & $csc /codepage:65001 /nologo /platform:x64 @refs "/out:$out\MotionTests.exe" $motionFiles tests\MotionTests.cs tests\ObservationTests.cs tests\ParkingTests.cs tests\DatabaseTests.cs
    Assert-ExitCode 'Build motion test'
    & "$out\MotionTests.exe"
    Assert-ExitCode 'Motion tests'
    & $csc /codepage:65001 /nologo /platform:x64 /r:System.Web.Extensions.dll @refs /main:DsxDirect.EndToEnd "/out:$out\TestStand.exe" *.cs tests\*.cs support\Config32.cs
    Assert-ExitCode 'Build synthetic integration test'
    Set-Location $root
    & $Python -c "import sys, struct; assert sys.version_info >= (3,11) and struct.calcsize('P') == 8"
    Assert-ExitCode 'Python x64'
    & $Python tools\dsx_direct_contractcheck.py "$out\TestStand.exe"
    Assert-ExitCode 'Synthetic controller-to-slide integration'
    $arguments = '-m PyInstaller --noconfirm --workpath "{0}\work" --distpath "{0}\dist" "{1}\DSX1000.spec"' -f $out, $PSScriptRoot
    $build = Start-Process -FilePath $Python -ArgumentList $arguments -NoNewWindow -Wait -PassThru -RedirectStandardError "$out\package.log" -RedirectStandardOutput "$out\package.stdout"
    if ($build.ExitCode -ne 0) { throw "PyInstaller failed, see $out\package.log" }
    $app = "$out\dist\DSX1000"
    Copy-Item "$out\DsxDirectHost.exe" $app
    Copy-Item "$out\DsxConfig64.exe" $app
    Copy-Item "$out\DsxConfig64.exe.config" $app
    Copy-Item "$out\DsxConfig32.exe" $app
    Copy-Item "$out\DsxConfig32.exe.config" $app
    Copy-Item "$root\LICENSE" $app
    Copy-Item "$PSScriptRoot\README.txt" $app
    Get-ChildItem "$PSScriptRoot\*.txt" | Where-Object { $_.Name -ne 'README.txt' } | Copy-Item -Destination $app
    $result = Start-Process -FilePath "$app\DSX1000.exe" -ArgumentList @('--self-test',('"' + $out + '"')) -Wait -PassThru
    if ($result.ExitCode -ne 0 -or !(Test-Path "$out\selftest.json")) { throw 'Portable self-test failed' }
    $test = Get-Content "$out\selftest.json" -Encoding UTF8 -Raw | ConvertFrom-Json
    if (!$test.passed) { throw 'Validation incomplete' }
    Copy-Item "$out\selftest.json" "$app\build-selftest.json"
    [IO.File]::WriteAllText("$app\Review.cmd", "@echo off" + [Environment]::NewLine + 'start "" "%~dp0DSX1000.exe" --review' + [Environment]::NewLine, [Text.Encoding]::ASCII)
    # Use standard '/' ZIP names so the same package also extracts correctly on macOS.
    & $Python -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[2], 'DSX1000')" "$out\DSX1000" "$out\dist"
    Assert-ExitCode 'Portable ZIP'
    Get-FileHash "$out\DSX1000.zip"
} finally { Pop-Location }

# PowerShell 7, Windows x64. Extract the pinned release archives into a new directory.
# Ruby: the official x64-mswin64 package, checked with the SHA-256 file next to it unless pinned below.
param([Parameter(Mandatory)][string]$Destination, [string]$RubyVersion = '3.4.11')

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) {
    throw "Choose a new directory for the dependencies: $Destination"
}
$root = (New-Item -ItemType Directory -Path $Destination).FullName

function Expand-VerifiedArchive([string]$Name, [string]$Uri, [string]$Sha256) {
    $archive = Join-Path $root "$Name.zip"
    Invoke-WebRequest -Uri $Uri -OutFile $archive
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $Sha256) {
        throw "SHA256 mismatch: $Name"
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $root
}

$ruby = "ruby-$RubyVersion-x64-mswin64_140"
$package = "https://cache.ruby-lang.org/pub/ruby/binaries/mswin64/$ruby.zip"
$sum = if ($RubyVersion -eq '3.4.11') { '19999bd86d80a704b2b6e4088ece10dc9a39009dd9bd5c626b2cc6f497bdb8c5' }
else { ([string](Invoke-RestMethod -Uri "$package.sha256")).Trim().Split(' ')[0] }
Expand-VerifiedArchive ruby $package $sum
# LibTorch 2.15.0 CPU from the torch wheel on PyPI (torch/include, torch/lib with .lib and DLL files,
# torch/share). New address and SHA-256: python3 -B tools/libtorch_fetch.py VERSION --windows
Expand-VerifiedArchive torch `
    'https://files.pythonhosted.org/packages/74/0b/a57c0b58a64b7a197dc40fc464bb96c0de867f95a2b1cbb3ec9e54414fde/torch-2.15.0-cp312-cp312-win_amd64.whl' `
    'f2bd0a3709a7493a6ef2ac5a654111242a854439f7558f910b6b653b56f7504d'

$env:LIBTORCH = Join-Path $root 'torch'
$env:Path = "$root\$ruby\bin;$env:Path"

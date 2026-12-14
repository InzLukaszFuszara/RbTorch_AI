# PowerShell 7, Windows x64. Extract the pinned release archives into a new directory.
param([Parameter(Mandatory)][string]$Destination)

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

Expand-VerifiedArchive ruby `
    'https://cache.ruby-lang.org/pub/ruby/binaries/mswin64/ruby-3.4.11-x64-mswin64_140.zip' `
    '19999bd86d80a704b2b6e4088ece10dc9a39009dd9bd5c626b2cc6f497bdb8c5'
Expand-VerifiedArchive libtorch `
    'https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.8.0%2Bcpu.zip' `
    'bf0079104e068dcbd60b2f8de589dc725282cbe865a85016cc5b8aa46cab519d'

$env:LIBTORCH = Join-Path $root 'libtorch'
$env:Path = "$root\ruby-3.4.11-x64-mswin64_140\bin;$env:Path"

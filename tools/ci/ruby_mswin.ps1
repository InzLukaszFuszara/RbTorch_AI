# PowerShell 7 w środowisku x64 Visual Studio. Umieszcza Ruby x64-mswin64 w nowym katalogu Destination:
# gotową paczkę z cache.ruby-lang.org, a gdy jej nie ma (serie 3.1-3.3), Ruby zbudowany ze źródeł.
param([Parameter(Mandatory)][string]$Version, [Parameter(Mandatory)][string]$Destination)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$site = 'https://cache.ruby-lang.org/pub/ruby'
$work = (New-Item -ItemType Directory -Path "$Destination-work").FullName

function Get-VerifiedFile([string]$Uri, [string]$Sha256) {
    $file = Join-Path $work (Split-Path $Uri -Leaf)
    Invoke-WebRequest -Uri $Uri -OutFile $file
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Sha256) { throw "SHA256 mismatch: $Uri" }
    $file
}

function Expand-Package([string]$Uri) {
    $sum = [string](Invoke-RestMethod -Uri "$Uri.sha256")
    $archive = Get-VerifiedFile $Uri ($sum.Trim() -split '\s+')[0]
    7z x $archive "-o$work" -bso0
    Move-Item (Join-Path $work ([IO.Path]::GetFileNameWithoutExtension($Uri))) $Destination
}

function Build-Ruby {
    $line = (Invoke-RestMethod -Uri "$site/index.txt") -split "`n" | Where-Object { $_ -match "/ruby-$([regex]::Escape($Version))\.tar\.gz\s" }
    $fields = $line -split '\s+'
    $archive = Get-VerifiedFile $fields[1] $fields[3]
    Invoke-WebRequest -OutFile "$work\vcpkg.7z" `
        -Uri 'https://github.com/ruby/setup-msys2-gcc/releases/latest/download/vcpkg-x64-windows.7z'
    7z x "$work\vcpkg.7z" "-o$work\vcpkg" -bso0
    $libraries = "$work\vcpkg\installed\x64-windows"
    tar -xf $archive -C $work
    $source = "$work\ruby-$Version"
    # Bez C4013 jako błędu mkmf uznaje brakujące funkcje za dostępne (poprawione w Ruby 3.4).
    $makefile = "$source\win32\Makefile.sub"
    (Get-Content $makefile -Raw) -replace '(-we4028 -we4142 -we4047)(?! -we4013)', '$1 -we4013' | Set-Content $makefile -NoNewline

    New-Item -ItemType Directory -Path "$work\build" | Out-Null
    Push-Location "$work\build"
    $env:Path = "$libraries\bin;$env:Path"
    # Gem nie używa OpenSSL, a biblioteka z vcpkg może być za nowa dla starszych serii.
    cmd /c "$source\win32\configure.bat" "--prefix=$($Destination.Replace('\', '/'))" --disable-install-doc `
        --without-ext=openssl "--with-opt-dir=$($libraries.Replace('\', '/'))"
    nmake -nologo
    nmake -nologo install-nodoc
    Pop-Location
    Copy-Item "$libraries\bin\*.dll" "$Destination\bin" -Exclude 'libcrypto*', 'libssl*', 'legacy*'
    # mkmf dodałby ścieżkę bibliotek z tej maszyny do każdego rozszerzenia.
    $config = (Get-ChildItem "$Destination\lib\ruby" -Recurse -Filter rbconfig.rb).FullName
    (Get-Content $config -Raw) -replace '[^\s"]*--with-opt-dir=[^\s"]*', '' | Set-Content $config -NoNewline
    Select-String -Path $config -Pattern 'configure_args'
}

$package = "$site/binaries/mswin64/ruby-$Version-x64-mswin64_140.zip"
$found = Invoke-WebRequest -Uri $package -Method Head -SkipHttpErrorCheck
if ($found.StatusCode -eq 200) { Expand-Package $package } else { Build-Ruby }

# Wine nie ma pełnych bibliotek C++ z Visual Studio.
Copy-Item "$env:VCToolsRedistDir\x64\Microsoft.VC143.CRT\*.dll" "$Destination\bin"
$minitest = Get-VerifiedFile 'https://rubygems.org/downloads/minitest-5.27.0.gem' '2d3b17f8a36fe7801c1adcffdbc38233b938eb0b4966e97a6739055a45fa77d5'
& "$Destination\bin\ruby.exe" -v
& "$Destination\bin\ruby.exe" -S gem install --local --no-document $minitest
& "$Destination\bin\ruby.exe" -rpsych -rzlib -e 'abort RUBY_PLATFORM unless RUBY_PLATFORM == %q(x64-mswin64_140)'

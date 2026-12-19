[CmdletBinding()]
param([switch]$Check, [switch]$Registered)

$ErrorActionPreference = 'Stop'
$wakePhrases = @('hey pilot', 'start pilot', 'wake pilot', 'open pilot')
$ignoredPhrases = @('pilot', 'stop', 'stop pilot', 'stop listener', 'quit pilot', 'pause pilot', 'autopilot', 'pilot light')
$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'

function Get-EnglishRecognizer {
    Add-Type -AssemblyName System.Speech
    $recognizers = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
    $recognizer = $recognizers | Where-Object { $_.Culture.Name -eq 'en-US' } | Select-Object -First 1
    if (-not $recognizer) {
        $recognizer = $recognizers | Where-Object {
            $_.Culture.TwoLetterISOLanguageName -eq 'en'
        } | Select-Object -First 1
    }
    if (-not $recognizer) {
        throw 'Install English Speech in Windows Settings to use the Pilot wake listener.'
    }
    return $recognizer
}

function New-WakeEngine($Recognizer) {
    $engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new($Recognizer)
    try {
        $choices = [System.Speech.Recognition.Choices]::new()
        $choices.Add([string[]]($wakePhrases + $ignoredPhrases))
        $builder = [System.Speech.Recognition.GrammarBuilder]::new()
        $builder.Culture = $Recognizer.Culture
        $builder.Append($choices)
        $cmdGrammar = [System.Speech.Recognition.Grammar]::new($builder)
        $cmdGrammar.Name = 'WakeCommands'
        $cmdGrammar.Weight = 1.0
        $engine.LoadGrammar($cmdGrammar)
        $dictGrammar = [System.Speech.Recognition.DictationGrammar]::new()
        $dictGrammar.Name = 'BackgroundDictation'
        $dictGrammar.Weight = 0.70
        $engine.LoadGrammar($dictGrammar)
        return $engine
    } catch {
        $engine.Dispose()
        throw
    }
}

function Write-WakeLog([string]$Message) {
    try {
        $base = if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'Pilot' } else { Join-Path $HOME '.pilot' }
        if (-not (Test-Path -LiteralPath $base)) {
            $null = New-Item -ItemType Directory -Path $base -Force
        }
        $logPath = Join-Path $base 'wake_listener.log'
        if ((Test-Path -LiteralPath $logPath) -and (Get-Item -LiteralPath $logPath).Length -gt 262144) {
            $tail = Get-Content -LiteralPath $logPath -Tail 200 -Encoding UTF8 -ErrorAction SilentlyContinue
            Set-Content -LiteralPath $logPath -Value $tail -Encoding UTF8
        }
        $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        Add-Content -LiteralPath $logPath -Value "[$stamp] $Message" -Encoding UTF8
    } catch {
    }
}

function Enter-Mutex($Mutex, [int]$TimeoutMs = 0) {
    try { return $Mutex.WaitOne($TimeoutMs) }
    catch [System.Threading.AbandonedMutexException] { return $true }
}

function Test-PilotOpen($Desktop) {
    if (-not (Enter-Mutex $Desktop)) { return $true }
    $Desktop.ReleaseMutex()
    return $false
}

function Test-WakeResult($Result) {
    if ($null -eq $Result) { return $false }
    if ($null -ne $Result.Grammar -and $Result.Grammar.Name -ne 'WakeCommands') { return $false }
    return $Result.Confidence -ge 0.70 -and $Result.Text -in $wakePhrases
}

function Test-WakeRegistered {
    if (-not $Registered) { return $true }
    try {
        $null = Get-ItemPropertyValue -Path $runKey -Name 'PilotWakeListener' -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

function Wait-WakePhrase($Recognizer, $Desktop, $StopSignal) {
    $engine = New-WakeEngine $Recognizer
    $eventName = 'Pilot.WakeRecognition'
    $rejectedName = 'Pilot.WakeRejected'
    $completedName = 'Pilot.WakeCompleted'
    try {
        $engine.SetInputToDefaultAudioDevice()
        Register-ObjectEvent -InputObject $engine -EventName SpeechRecognized -SourceIdentifier $eventName | Out-Null
        Register-ObjectEvent -InputObject $engine -EventName SpeechRecognitionRejected -SourceIdentifier $rejectedName | Out-Null
        Register-ObjectEvent -InputObject $engine -EventName RecognizeCompleted -SourceIdentifier $completedName | Out-Null
        $engine.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Multiple)
        while (-not $StopSignal.WaitOne(0) -and -not (Test-PilotOpen $Desktop) -and (Test-WakeRegistered)) {
            $heard = Wait-Event -Timeout 1
            if ($null -ne $heard) {
                $sid = $heard.SourceIdentifier
                if ($sid -eq $eventName) {
                    Remove-Event -EventIdentifier $heard.EventIdentifier
                    $res = $heard.SourceEventArgs.Result
                    $wakeMatch = Test-WakeResult $res
                    if ($null -ne $res -and ($null -eq $res.Grammar -or $res.Grammar.Name -eq 'WakeCommands')) {
                        Write-WakeLog ("Heard '{0}' (conf={1:F2}) -> {2}" -f $res.Text, $res.Confidence, $(if ($wakeMatch) { 'wake' } else { 'ignored' }))
                    }
                    if ($wakeMatch) { return $true }
                } elseif ($sid -eq $rejectedName) {
                    Remove-Event -EventIdentifier $heard.EventIdentifier
                    $res = $heard.SourceEventArgs.Result
                    if ($null -ne $res -and $res.Text -and ($null -eq $res.Grammar -or $res.Grammar.Name -eq 'WakeCommands')) {
                        Write-WakeLog ("Rejected '{0}' (conf={1:F2})" -f $res.Text, $res.Confidence)
                    }
                } elseif ($sid -eq $completedName) {
                    Remove-Event -EventIdentifier $heard.EventIdentifier
                    $err = $heard.SourceEventArgs.Error
                    Write-WakeLog ("Recognizer stopped unexpectedly ({0}); restarting" -f $(if ($err) { $err.Message } else { 'device change' }))
                    throw 'Recognizer stopped; rebuilding audio input.'
                }
            }
        }
        return $false
    } finally {
        try { $engine.RecognizeAsyncCancel() } catch {}
        Unregister-Event -SourceIdentifier $eventName -ErrorAction SilentlyContinue
        Unregister-Event -SourceIdentifier $rejectedName -ErrorAction SilentlyContinue
        Unregister-Event -SourceIdentifier $completedName -ErrorAction SilentlyContinue
        Remove-Event -SourceIdentifier $eventName -ErrorAction SilentlyContinue
        Remove-Event -SourceIdentifier $rejectedName -ErrorAction SilentlyContinue
        Remove-Event -SourceIdentifier $completedName -ErrorAction SilentlyContinue
        $engine.Dispose()
    }
}

function Start-DirectProcess([string]$FilePath, [string]$Arguments, [string]$WorkingDirectory) {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $FilePath
    $psi.Arguments = $Arguments
    $psi.WorkingDirectory = $WorkingDirectory
    $psi.UseShellExecute = $false
    return [System.Diagnostics.Process]::Start($psi)
}

function Start-PilotDesktop {
    $appFolder = Split-Path -Parent $PSScriptRoot
    $pilotExe = Join-Path $appFolder 'Pilot.exe'
    if ((Split-Path -Leaf $PSScriptRoot) -eq '_internal' -and (Test-Path -LiteralPath $pilotExe)) {
        return Start-DirectProcess $pilotExe '' $appFolder
    }
    $app = Join-Path $PSScriptRoot 'pilot_app.py'
    $python = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
    if (Test-Path -LiteralPath $python) {
        return Start-DirectProcess $python ('"' + $app + '"') $PSScriptRoot
    }
    $uv = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($uv) {
        $uvArgs = 'run --project "' + $PSScriptRoot + '" pythonw "' + $app + '"'
        return Start-DirectProcess $uv.Source $uvArgs $PSScriptRoot
    }
    $pythonCmd = Get-Command pythonw.exe -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        return Start-DirectProcess $pythonCmd.Source ('"' + $app + '"') $PSScriptRoot
    }
    throw 'Could not find Pilot.exe, .venv\Scripts\pythonw.exe, uv.exe, or pythonw.exe to launch Pilot.'
}

# Keep the recognizer and its microphone input idle while the desktop app owns the session.
function Invoke-PilotWake($Recognizer) {
    $wake = [System.Threading.Mutex]::new($false, 'Local\Pilot.Wake')
    $desktop = [System.Threading.Mutex]::new($false, 'Local\Pilot.Desktop')
    $microphone = [System.Threading.Mutex]::new($false, 'Local\Pilot.WakeMicrophone')
    $stopSignal = [System.Threading.EventWaitHandle]::new($false, 'ManualReset', 'Local\Pilot.WakeStop')
    $ownsWake = Enter-Mutex $wake 4000
    try {
        if (-not $ownsWake) { return }
        $null = $stopSignal.Reset()
        Write-WakeLog "Wake listener started ($($Recognizer.Culture.Name))"
        while (-not $stopSignal.WaitOne(0) -and (Test-WakeRegistered)) {
            if ((Test-PilotOpen $desktop) -or -not (Enter-Mutex $microphone)) {
                $null = $stopSignal.WaitOne(350)
                continue
            }
            try {
                $launch = -not (Test-PilotOpen $desktop) -and (Wait-WakePhrase $Recognizer $desktop $stopSignal)
            } catch {
                Write-WakeLog "Wake phrase loop error: $_"
                Write-Warning $_
                $launch = $false
                $null = $stopSignal.WaitOne(3000)
            } finally {
                $microphone.ReleaseMutex()
            }
            if ($launch -and -not $stopSignal.WaitOne(0) -and -not (Test-PilotOpen $desktop)) {
                try {
                    Write-WakeLog 'Launching Pilot desktop...'
                    $pilot = Start-PilotDesktop
                    try {
                        while (-not $pilot.HasExited -and -not $stopSignal.WaitOne(350)) {}
                        if ($pilot.HasExited) {
                            Write-WakeLog "Pilot desktop exited (code=$($pilot.ExitCode))"
                        }
                    } finally {
                        $pilot.Dispose()
                    }
                } catch {
                    Write-WakeLog "Failed to launch Pilot desktop: $_"
                    Write-Warning $_
                    $null = $stopSignal.WaitOne(3000)
                }
            }
        }
    } finally {
        if ($ownsWake) {
            Write-WakeLog 'Wake listener stopped'
            $wake.ReleaseMutex()
        }
        $stopSignal.Dispose()
        $microphone.Dispose()
        $desktop.Dispose()
        $wake.Dispose()
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    try {
        $recognizer = Get-EnglishRecognizer
        if ($Check) { Write-Output $recognizer.Culture.Name }
        else { Invoke-PilotWake $recognizer }
    } catch {
        if (-not $Check) { Write-WakeLog "Startup failure: $_" }
        Write-Error $_
        exit 1
    }
}

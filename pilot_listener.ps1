[CmdletBinding()]
param([switch]$Check, [switch]$Registered)

$ErrorActionPreference = 'Stop'
$wakePhrases = @('hey pilot', 'start pilot', 'wake pilot', 'open pilot', 'ok pilot', 'okay pilot', 'launch pilot', 'turn on pilot', 'hi pilot')
$singleWakeWord = 'pilot'
$ignoredPhrases = @('stop', 'stop pilot', 'stop listener', 'quit pilot', 'pause pilot', 'autopilot', 'pilot light', 'co pilot', 'copilot', 'the pilot', 'a pilot')
$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'

function Initialize-WakeSpinner {
    if ([System.Management.Automation.PSTypeName]'PilotWakeSpinner'.Type) { return }
    Add-Type -Language CSharp -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

public static class PilotWakeSpinner
{
    private const uint WS_POPUP = 0x80000000;
    private const uint WS_EX_LAYERED = 0x00080000;
    private const uint WS_EX_TRANSPARENT = 0x00000020;
    private const uint WS_EX_TOPMOST = 0x00000008;
    private const uint WS_EX_TOOLWINDOW = 0x00000080;
    private const uint WS_EX_NOACTIVATE = 0x08000000;
    private const uint ULW_ALPHA = 0x00000002;
    private const byte AC_SRC_OVER = 0x00;
    private const byte AC_SRC_ALPHA = 0x01;
    private const int SW_SHOWNA = 8;
    private const uint BI_RGB = 0;
    private const uint DIB_RGB_COLORS = 0;
    private const uint PM_REMOVE = 0x0001;
    private const int SM_XVIRTUALSCREEN = 76;
    private const int SM_YVIRTUALSCREEN = 77;
    private const int SM_CXVIRTUALSCREEN = 78;
    private const int SM_CYVIRTUALSCREEN = 79;

    private delegate IntPtr WndProcDelegate(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct SIZE { public int CX; public int CY; }

    [StructLayout(LayoutKind.Sequential)]
    private struct BLENDFUNCTION
    {
        public byte BlendOp;
        public byte BlendFlags;
        public byte SourceConstantAlpha;
        public byte AlphaFormat;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BITMAPINFOHEADER
    {
        public uint biSize;
        public int biWidth;
        public int biHeight;
        public ushort biPlanes;
        public ushort biBitCount;
        public uint biCompression;
        public uint biSizeImage;
        public int biXPelsPerMeter;
        public int biYPelsPerMeter;
        public uint biClrUsed;
        public uint biClrImportant;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MSG
    {
        public IntPtr hwnd;
        public uint message;
        public IntPtr wParam;
        public IntPtr lParam;
        public uint time;
        public POINT pt;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct WNDCLASSEXW
    {
        public uint cbSize;
        public uint style;
        public WndProcDelegate lpfnWndProc;
        public int cbClsExtra;
        public int cbWndExtra;
        public IntPtr hInstance;
        public IntPtr hIcon;
        public IntPtr hCursor;
        public IntPtr hbrBackground;
        public string lpszMenuName;
        public string lpszClassName;
        public IntPtr hIconSm;
    }

    [DllImport("user32.dll")]
    private static extern bool SetProcessDpiAwarenessContext(IntPtr dpiContext);

    [DllImport("user32.dll")]
    private static extern uint GetDpiForSystem();

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int nIndex);

    [DllImport("user32.dll")]
    private static extern IntPtr DefWindowProcW(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern ushort RegisterClassExW(ref WNDCLASSEXW lpwcx);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern bool UnregisterClassW(string lpClassName, IntPtr hInstance);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateWindowExW(
        uint exStyle, string className, string windowName, uint style,
        int x, int y, int width, int height,
        IntPtr hWndParent, IntPtr hMenu, IntPtr hInstance, IntPtr lpParam);

    [DllImport("user32.dll")]
    private static extern bool DestroyWindow(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

    [DllImport("user32.dll")]
    private static extern bool GetCursorPos(out POINT lpPoint);

    [DllImport("user32.dll")]
    private static extern IntPtr GetDC(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern int ReleaseDC(IntPtr hWnd, IntPtr hDC);

    [DllImport("user32.dll")]
    private static extern bool UpdateLayeredWindow(
        IntPtr hWnd, IntPtr hdcDst, ref POINT pptDst, ref SIZE psize,
        IntPtr hdcSrc, ref POINT pptSrc, uint crKey, ref BLENDFUNCTION pblend, uint dwFlags);

    [DllImport("user32.dll")]
    private static extern bool PeekMessageW(out MSG lpMsg, IntPtr hWnd, uint min, uint max, uint remove);

    [DllImport("user32.dll")]
    private static extern bool TranslateMessage(ref MSG lpMsg);

    [DllImport("user32.dll")]
    private static extern IntPtr DispatchMessageW(ref MSG lpMsg);

    [DllImport("gdi32.dll")]
    private static extern IntPtr CreateCompatibleDC(IntPtr hdc);

    [DllImport("gdi32.dll")]
    private static extern bool DeleteDC(IntPtr hdc);

    [DllImport("gdi32.dll")]
    private static extern IntPtr SelectObject(IntPtr hdc, IntPtr hgdiobj);

    [DllImport("gdi32.dll")]
    private static extern bool DeleteObject(IntPtr hObject);

    [DllImport("gdi32.dll")]
    private static extern IntPtr CreateDIBSection(
        IntPtr hdc, ref BITMAPINFOHEADER pbmi, uint iUsage,
        out IntPtr ppvBits, IntPtr hSection, uint dwOffset);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr GetModuleHandleW(string lpModuleName);

    private sealed class RunToken { public volatile bool Cancelled; }

    private static readonly object _sync = new object();
    private static RunToken _activeToken;
    private static Thread _thread;
    private static bool _dpiInit;
    private static int _seq;

    private static void EnsureDpi()
    {
        if (_dpiInit) return;
        _dpiInit = true;
        try { SetProcessDpiAwarenessContext((IntPtr)(-4)); } catch { }
    }

    private static void ClampToVirtualScreen(int x, int y, int size, out int cx, out int cy)
    {
        int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
        int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
        int vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
        int vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
        if (vw <= 0) vw = 1920;
        if (vh <= 0) vh = 1080;
        cx = Math.Max(vx, Math.Min(vx + vw - size, x));
        cy = Math.Max(vy, Math.Min(vy + vh - size, y));
    }

    public static void BeepAsync(int frequency, int durationMs)
    {
        ThreadPool.QueueUserWorkItem(delegate(object _)
        {
            try { Console.Beep(frequency, durationMs); } catch { }
        });
    }

    public static void Start(EventWaitHandle readyEvent, int maxMs)
    {
        Thread oldThread;
        RunToken token = new RunToken();
        lock (_sync)
        {
            if (_activeToken != null) _activeToken.Cancelled = true;
            oldThread = _thread;
            _activeToken = token;
            int id = Interlocked.Increment(ref _seq);
            Thread t = new Thread(delegate() { Run(readyEvent, maxMs, id, token); });
            t.IsBackground = true;
            t.Name = "PilotWakeSpinner";
            _thread = t;
            t.Start();
        }
        if (oldThread != null && oldThread.IsAlive && Thread.CurrentThread != oldThread)
        {
            try { oldThread.Join(200); } catch { }
        }
    }

    public static void Stop()
    {
        Thread t;
        lock (_sync)
        {
            if (_activeToken != null) _activeToken.Cancelled = true;
            t = _thread;
        }
        if (t != null && t.IsAlive && Thread.CurrentThread != t)
        {
            try { t.Join(500); } catch { }
        }
        lock (_sync)
        {
            if (_thread == t)
            {
                _thread = null;
                _activeToken = null;
            }
        }
    }

    private static void Run(EventWaitHandle readyEvent, int maxMs, int id, RunToken token)
    {
        IntPtr hinst = IntPtr.Zero;
        IntPtr hwnd = IntPtr.Zero;
        IntPtr screenDc = IntPtr.Zero;
        IntPtr memDc = IntPtr.Zero;
        IntPtr hbmp = IntPtr.Zero;
        IntPtr oldBmp = IntPtr.Zero;
        bool registered = false;
        string clsName = "PilotWakeRing_" + id.ToString() + "_" + Environment.TickCount.ToString();
        WndProcDelegate wndProc = new WndProcDelegate(DefWindowProcW);
        try
        {
            EnsureDpi();
            double dpi = 96.0;
            try
            {
                uint sysDpi = GetDpiForSystem();
                if (sysDpi > 0) dpi = (double)sysDpi;
            }
            catch { dpi = 96.0; }

            double scale = Math.Max(0.75, Math.Min(4.0, dpi / 96.0));
            int size = Math.Max(40, (int)Math.Round(56.0 * scale));
            double radius = 22.0 * scale;
            double halfStroke = 2.4 * scale;
            int anchorDx = -size / 2 + (int)Math.Round(4.0 * scale);
            int anchorDy = -size / 2 + (int)Math.Round(7.0 * scale);
            double arcSpan = 240.0 * Math.PI / 180.0;
            double twoPi = Math.PI * 2.0;

            double center = (size - 1) * 0.5;
            int count = 0;
            int cap = size * size;
            int[] pixOff = new int[cap];
            double[] pixCov = new double[cap];
            double[] pixAng = new double[cap];
            for (int y = 0; y < size; y++)
            {
                double dy = y - center;
                for (int x = 0; x < size; x++)
                {
                    double dx = x - center;
                    double dist = Math.Sqrt(dx * dx + dy * dy);
                    double edge = Math.Abs(dist - radius);
                    if (edge <= halfStroke + 1.0)
                    {
                        double cov = Math.Max(0.0, Math.Min(1.0, (halfStroke + 0.5 - edge)));
                        double ang = Math.Atan2(dy, dx);
                        if (ang < 0.0) ang += twoPi;
                        pixOff[count] = (y * size + x) * 4;
                        pixCov[count] = cov;
                        pixAng[count] = ang;
                        count++;
                    }
                }
            }

            hinst = GetModuleHandleW(null);
            WNDCLASSEXW wc = new WNDCLASSEXW();
            wc.cbSize = (uint)Marshal.SizeOf(typeof(WNDCLASSEXW));
            wc.lpfnWndProc = wndProc;
            wc.hInstance = hinst;
            wc.lpszClassName = clsName;
            if (RegisterClassExW(ref wc) == 0) return;
            registered = true;

            POINT pt;
            GetCursorPos(out pt);
            int px, py;
            ClampToVirtualScreen(pt.X + anchorDx, pt.Y + anchorDy, size, out px, out py);

            uint exStyle = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            hwnd = CreateWindowExW(exStyle, clsName, "PilotStarting", WS_POPUP, px, py, size, size, IntPtr.Zero, IntPtr.Zero, hinst, IntPtr.Zero);
            if (hwnd == IntPtr.Zero) return;

            screenDc = GetDC(IntPtr.Zero);
            if (screenDc == IntPtr.Zero) return;
            memDc = CreateCompatibleDC(screenDc);
            if (memDc == IntPtr.Zero) return;

            BITMAPINFOHEADER bmi = new BITMAPINFOHEADER();
            bmi.biSize = (uint)Marshal.SizeOf(typeof(BITMAPINFOHEADER));
            bmi.biWidth = size;
            bmi.biHeight = -size;
            bmi.biPlanes = 1;
            bmi.biBitCount = 32;
            bmi.biCompression = BI_RGB;
            IntPtr bitsPtr;
            hbmp = CreateDIBSection(memDc, ref bmi, DIB_RGB_COLORS, out bitsPtr, IntPtr.Zero, 0);
            if (hbmp == IntPtr.Zero || bitsPtr == IntPtr.Zero) return;
            oldBmp = SelectObject(memDc, hbmp);

            byte[] buf = new byte[size * size * 4];
            POINT srcPt = new POINT();
            SIZE sizeS = new SIZE();
            sizeS.CX = size;
            sizeS.CY = size;
            BLENDFUNCTION blend = new BLENDFUNCTION();
            blend.BlendOp = AC_SRC_OVER;
            blend.SourceConstantAlpha = 255;
            blend.AlphaFormat = AC_SRC_ALPHA;
            MSG msg;

            Stopwatch sw = Stopwatch.StartNew();
            double prevS = 0.0;
            double angle = 0.0;
            ShowWindow(hwnd, SW_SHOWNA);

            while (!token.Cancelled && sw.ElapsedMilliseconds < maxMs)
            {
                if (readyEvent != null)
                {
                    bool ready = false;
                    try { ready = readyEvent.WaitOne(0); } catch { ready = true; }
                    if (ready) break;
                }
                while (PeekMessageW(out msg, hwnd, 0, 0, PM_REMOVE))
                {
                    TranslateMessage(ref msg);
                    DispatchMessageW(ref msg);
                }

                double nowS = sw.Elapsed.TotalSeconds;
                double dt = nowS - prevS;
                if (dt > 0.05) dt = 0.05;
                if (dt < 0.0) dt = 0.0;
                prevS = nowS;
                angle = (angle + dt * 5.8) % twoPi;

                Array.Clear(buf, 0, buf.Length);
                for (int i = 0; i < count; i++)
                {
                    double behind = angle - pixAng[i];
                    if (behind < 0.0) behind += twoPi;
                    double r, g, b, a;
                    if (behind <= arcSpan)
                    {
                        double t = 1.0 - (behind / arcSpan);
                        r = 228.0 + (98.0 - 228.0) * (1.0 - t);
                        g = 228.0 + (98.0 - 228.0) * (1.0 - t);
                        b = 232.0 + (106.0 - 232.0) * (1.0 - t);
                        a = pixCov[i] * (0.22 + 0.78 * Math.Pow(t, 1.35));
                    }
                    else
                    {
                        r = 228.0; g = 228.0; b = 232.0;
                        a = pixCov[i] * 0.16;
                    }
                    if (a <= 0.002) continue;
                    int ai = Math.Max(0, Math.Min(255, (int)(a * 255.0 + 0.5)));
                    int bi = Math.Max(0, Math.Min(ai, (int)(b * a + 0.5)));
                    int gi = Math.Max(0, Math.Min(ai, (int)(g * a + 0.5)));
                    int ri = Math.Max(0, Math.Min(ai, (int)(r * a + 0.5)));
                    int off = pixOff[i];
                    buf[off] = (byte)bi;
                    buf[off + 1] = (byte)gi;
                    buf[off + 2] = (byte)ri;
                    buf[off + 3] = (byte)ai;
                }

                GetCursorPos(out pt);
                ClampToVirtualScreen(pt.X + anchorDx, pt.Y + anchorDy, size, out px, out py);
                POINT dstPt = new POINT();
                dstPt.X = px;
                dstPt.Y = py;
                Marshal.Copy(buf, 0, bitsPtr, buf.Length);
                UpdateLayeredWindow(hwnd, screenDc, ref dstPt, ref sizeS, memDc, ref srcPt, 0, ref blend, ULW_ALPHA);
                Thread.Sleep(16);
            }
        }
        catch { }
        finally
        {
            if (memDc != IntPtr.Zero && oldBmp != IntPtr.Zero) SelectObject(memDc, oldBmp);
            if (hbmp != IntPtr.Zero) DeleteObject(hbmp);
            if (memDc != IntPtr.Zero) DeleteDC(memDc);
            if (screenDc != IntPtr.Zero) ReleaseDC(IntPtr.Zero, screenDc);
            if (hwnd != IntPtr.Zero) DestroyWindow(hwnd);
            if (registered && hinst != IntPtr.Zero) UnregisterClassW(clsName, hinst);
            GC.KeepAlive(wndProc);
        }
    }
}
'@
}

function Start-WakeSpinner($ReadyEvent) {
    try {
        Initialize-WakeSpinner
        [PilotWakeSpinner]::Start($ReadyEvent, 20000)
    } catch {
        Write-WakeLog "Spinner start failed: $_"
    }
}

function Stop-WakeSpinner {
    try {
        if ([System.Management.Automation.PSTypeName]'PilotWakeSpinner'.Type) {
            [PilotWakeSpinner]::Stop()
        }
    } catch {
    }
}

function Invoke-WakeBeep {
    try {
        if ([System.Management.Automation.PSTypeName]'PilotWakeSpinner'.Type) {
            [PilotWakeSpinner]::BeepAsync(880, 65)
        } else {
            [Console]::Beep(880, 65)
        }
    } catch {
    }
}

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
        $choices.Add([string[]](@($singleWakeWord) + $wakePhrases + $ignoredPhrases))
        $builder = [System.Speech.Recognition.GrammarBuilder]::new()
        $builder.Culture = $Recognizer.Culture
        $builder.Append($choices)
        $cmdGrammar = [System.Speech.Recognition.Grammar]::new($builder)
        $cmdGrammar.Name = 'WakeCommands'
        $cmdGrammar.Weight = 1.0
        $engine.LoadGrammar($cmdGrammar)
        $dictGrammar = [System.Speech.Recognition.DictationGrammar]::new()
        $dictGrammar.Name = 'BackgroundDictation'
        $dictGrammar.Weight = 0.30
        $engine.LoadGrammar($dictGrammar)
        $engine.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(180)
        $engine.EndSilenceTimeoutAmbiguous = [TimeSpan]::FromMilliseconds(220)
        $engine.InitialSilenceTimeout = [TimeSpan]::Zero
        $engine.BabbleTimeout = [TimeSpan]::Zero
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
    if ($Result.Text -in $wakePhrases) { return $Result.Confidence -ge 0.58 }
    if ($Result.Text -eq $singleWakeWord) { return $Result.Confidence -ge 0.78 }
    return $false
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

function Wait-WakePhrase($Recognizer, $Desktop, $StopSignal, $StartupReady = $null) {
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
        $nextRegCheck = [DateTime]::UtcNow
        $regOk = $true
        $watchedSids = @($eventName, $rejectedName, $completedName)
        while (-not $StopSignal.WaitOne(0) -and -not (Test-PilotOpen $Desktop)) {
            $nowUtc = [DateTime]::UtcNow
            if ($nowUtc -ge $nextRegCheck) {
                $regOk = Test-WakeRegistered
                $nextRegCheck = $nowUtc.AddSeconds(1)
            }
            if (-not $regOk) { break }
            $heard = Get-Event -ErrorAction SilentlyContinue | Where-Object { $_.SourceIdentifier -in $watchedSids } | Select-Object -First 1
            if ($null -eq $heard) {
                Start-Sleep -Milliseconds 25
                continue
            }
            if ($null -ne $heard) {
                $sid = $heard.SourceIdentifier
                if ($sid -eq $eventName) {
                    Remove-Event -EventIdentifier $heard.EventIdentifier
                    $res = $heard.SourceEventArgs.Result
                    $wakeMatch = Test-WakeResult $res
                    if ($null -ne $res -and ($null -eq $res.Grammar -or $res.Grammar.Name -eq 'WakeCommands')) {
                        Write-WakeLog ("Heard '{0}' (conf={1:F2}) -> {2}" -f $res.Text, $res.Confidence, $(if ($wakeMatch) { 'wake' } else { 'ignored' }))
                    }
                    if ($wakeMatch) {
                        if ($null -ne $StartupReady) {
                            $null = $StartupReady.Reset()
                            Start-WakeSpinner $StartupReady
                        }
                        Invoke-WakeBeep
                        return $true
                    }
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

function Start-PilotDesktop([switch]$FromWake) {
    $wakeArg = if ($FromWake) { ' --from-wake' } else { '' }
    $appFolder = Split-Path -Parent $PSScriptRoot
    $pilotExe = Join-Path $appFolder 'Pilot.exe'
    if ((Split-Path -Leaf $PSScriptRoot) -eq '_internal' -and (Test-Path -LiteralPath $pilotExe)) {
        return Start-DirectProcess $pilotExe $(if ($FromWake) { '--from-wake' } else { '' }) $appFolder
    }
    $app = Join-Path $PSScriptRoot 'pilot_app.py'
    $python = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
    if (Test-Path -LiteralPath $python) {
        return Start-DirectProcess $python ('"' + $app + '"' + $wakeArg) $PSScriptRoot
    }
    $uv = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($uv) {
        $uvArgs = 'run --project "' + $PSScriptRoot + '" pythonw "' + $app + '"' + $wakeArg
        return Start-DirectProcess $uv.Source $uvArgs $PSScriptRoot
    }
    $pythonCmd = Get-Command pythonw.exe -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        return Start-DirectProcess $pythonCmd.Source ('"' + $app + '"' + $wakeArg) $PSScriptRoot
    }
    throw 'Could not find Pilot.exe, .venv\Scripts\pythonw.exe, uv.exe, or pythonw.exe to launch Pilot.'
}

# Keep the recognizer and its microphone input idle while the desktop app owns the session.
function Invoke-PilotWake($Recognizer) {
    $wake = [System.Threading.Mutex]::new($false, 'Local\Pilot.Wake')
    $desktop = [System.Threading.Mutex]::new($false, 'Local\Pilot.Desktop')
    $microphone = [System.Threading.Mutex]::new($false, 'Local\Pilot.WakeMicrophone')
    $stopSignal = [System.Threading.EventWaitHandle]::new($false, 'ManualReset', 'Local\Pilot.WakeStop')
    $startupReady = [System.Threading.EventWaitHandle]::new($false, 'ManualReset', 'Local\Pilot.StartupReady')
    $ownsWake = Enter-Mutex $wake 4000
    try {
        if (-not $ownsWake) { return }
        $null = $stopSignal.Reset()
        Initialize-WakeSpinner
        Write-WakeLog "Wake listener started ($($Recognizer.Culture.Name))"
        while (-not $stopSignal.WaitOne(0) -and (Test-WakeRegistered)) {
            if ((Test-PilotOpen $desktop) -or -not (Enter-Mutex $microphone)) {
                $null = $stopSignal.WaitOne(350)
                continue
            }
            try {
                $launch = -not (Test-PilotOpen $desktop) -and (Wait-WakePhrase $Recognizer $desktop $stopSignal $startupReady)
            } catch {
                Write-WakeLog "Wake phrase loop error: $_"
                Write-Warning $_
                $launch = $false
                Stop-WakeSpinner
                $null = $stopSignal.WaitOne(3000)
            } finally {
                $microphone.ReleaseMutex()
            }
            if ($launch -and -not $stopSignal.WaitOne(0) -and -not (Test-PilotOpen $desktop)) {
                try {
                    Write-WakeLog 'Launching Pilot desktop...'
                    $pilot = Start-PilotDesktop -FromWake
                    try {
                        while (-not $pilot.HasExited -and -not $stopSignal.WaitOne(350)) {}
                        Stop-WakeSpinner
                        if ($pilot.HasExited) {
                            Write-WakeLog "Pilot desktop exited (code=$($pilot.ExitCode))"
                        }
                    } finally {
                        $pilot.Dispose()
                    }
                } catch {
                    Stop-WakeSpinner
                    Write-WakeLog "Failed to launch Pilot desktop: $_"
                    Write-Warning $_
                    $null = $stopSignal.WaitOne(3000)
                }
            } elseif ($launch) {
                Stop-WakeSpinner
            }
        }
    } finally {
        Stop-WakeSpinner
        if ($ownsWake) {
            Write-WakeLog 'Wake listener stopped'
            $wake.ReleaseMutex()
        }
        $startupReady.Dispose()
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

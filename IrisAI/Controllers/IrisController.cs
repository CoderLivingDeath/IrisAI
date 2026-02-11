using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;
using System.ComponentModel.DataAnnotations;
using System.Diagnostics;
using System.Net.WebSockets;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Hosting;
using System.Net.Sockets;
using System.Net;
using Microsoft.Extensions.Configuration;

namespace IrisAI.Controllers
{
    [Route("iris")]
    public class IrisController : Controller
    {
        private readonly IrisAIService _service;

        public IrisController(IrisAIService service) => _service = service;

        public IActionResult Index() => View();

        [HttpPost("predict")]
        [Route("predict")]
        public async Task<IActionResult> Predict([FromBody] IrisPredicationModel model)
        {
            if (model == null || !ModelState.IsValid)
            {
                return BadRequest(Result<Prediction>.CreateError("Invalid input", errors: ModelState.Values
                    .SelectMany(v => v.Errors)
                    .Select(e => e.ErrorMessage)
                    .ToArray()));
            }

            var result = await _service.Predict(
                model.SepalLength,
                model.SepalWidth,
                model.PetalLength,
                model.PetalWidth);

            if (!result.Success)
                return Json(result.ToApiResult());

            return Json(result.ToApiResult());
        }
    }

    public class IrisPredicationModel
    {
        [Required]
        public double SepalLength { get; set; }

        [Required]
        public double SepalWidth { get; set; }

        [Required]
        public double PetalLength { get; set; }

        [Required]
        public double PetalWidth { get; set; }
    }

    public class Prediction
    {
        [JsonPropertyName("probabilities")]
        public double[] Probabilities { get; set; } = Array.Empty<double>();

        [JsonPropertyName("predicted_class")]
        public int PredictedClass { get; set; }

        [JsonPropertyName("predicted_species")]
        public string PredictedSpecies { get; set; } = string.Empty;
    }

    public class ApiResponse
    {
        [JsonPropertyName("success")]
        public bool Success { get; set; }

        [JsonPropertyName("data")]
        public PredictionData? Data { get; set; }

        [JsonPropertyName("error")]
        public string? Error { get; set; }
    }

    public class PredictionData
    {
        [JsonPropertyName("probabilities")]
        public double[] Probabilities { get; set; } = Array.Empty<double>();

        [JsonPropertyName("predicted_class")]
        public int PredictedClass { get; set; }

        [JsonPropertyName("predicted_species")]
        public string PredictedSpecies { get; set; } = string.Empty;
    }

    public class IrisAIService : IDisposable
    {
        private readonly string _basePath;
        private readonly string _pythonScriptPath;
        private readonly string _modelPath;
        private readonly int _port;
        private string WebSocketUrl => $"ws://localhost:{_port}";

        private readonly ILogger<IrisAIService> _logger;
        private Process? _pythonProcess;
        private ClientWebSocket? _webSocket;
        private readonly SemaphoreSlim _semaphore = new(1, 1);
        private bool _disposed;

        public IrisAIService(ILogger<IrisAIService> logger, IConfiguration config, IWebHostEnvironment env)
        {
            _logger = logger;
            _port = config.GetValue<int>("PythonServer:Port");
            _basePath = config.GetValue<string>("PythonServer:ModelPath") ?? "model";
            _pythonScriptPath = Path.Combine(_basePath, "main.py");
            _modelPath = Path.Combine(_basePath, "model_weights.csv");
            _logger.LogInformation("Python paths - Base: {Base}, Script: {Script}, Model: {Model}, Port: {Port}",
                _basePath, _pythonScriptPath, _modelPath, _port);
            StartPythonServer();
            Task.Delay(3000).Wait();
        }

        public int? GetServerPid()
        {
            return _pythonProcess?.Id;
        }

        public bool TestConnection()
        {
            try
            {
                if (_pythonProcess == null || _pythonProcess.HasExited)
                {
                    _logger.LogWarning("Python server not running during connection test");
                    return false;
                }

                _logger.LogDebug("Testing connection to {Url}...", WebSocketUrl);

                using var ws = new ClientWebSocket();
                var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                var connectTask = ws.ConnectAsync(new Uri(WebSocketUrl), cts.Token);

                if (!connectTask.Wait(TimeSpan.FromSeconds(5)))
                {
                    _logger.LogWarning("Connection timeout to {Url}", WebSocketUrl);
                    return false;
                }

                _logger.LogDebug("WebSocket state: {State}", ws.State);

                if (ws.State == WebSocketState.Open)
                {
                    ws.CloseAsync(WebSocketCloseStatus.NormalClosure, string.Empty, CancellationToken.None).Wait();
                    _logger.LogDebug("Connection test successful");
                    return true;
                }

                _logger.LogWarning("Connection test failed, state: {State}", ws.State);
                return false;
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Connection test failed to {Url}", WebSocketUrl);
                return false;
            }
        }

        private void StartPythonServer()
        {
            try
            {
                _logger.LogInformation("Checking for existing Python servers...");

                for (int i = 0; i < 3; i++)
                {
                    KillExistingServers();
                    if (!IsPortInUse(_port)) break;
                    _logger.LogInformation("Port {Port} still in use, waiting...", _port);
                    Task.Delay(1000).Wait();
                }

                _logger.LogInformation("Starting Python IrisAI server...");

                var pythonPath = FindPythonExecutable();
                _logger.LogInformation("Using Python: {Path}", pythonPath);

                var startInfo = new ProcessStartInfo
                {
                    FileName = pythonPath,
                    Arguments = $"\"{_pythonScriptPath}\" server --host localhost --port {_port} --model \"{_modelPath}\"",
                    WorkingDirectory = _basePath,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };

                _pythonProcess = Process.Start(startInfo);

                _pythonProcess.OutputDataReceived += (sender, args) =>
                {
                    if (!string.IsNullOrEmpty(args.Data))
                        _logger.LogInformation("[Python] {Message}", args.Data);
                };

                _pythonProcess.ErrorDataReceived += (sender, args) =>
                {
                    if (!string.IsNullOrEmpty(args.Data))
                        _logger.LogWarning("[Python] {Message}", args.Data);
                };

                _pythonProcess.BeginOutputReadLine();
                _pythonProcess.BeginErrorReadLine();

                _logger.LogInformation("Python IrisAI server started with PID {Pid}", _pythonProcess.Id);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to start Python IrisAI server");
                throw;
            }
        }

        private bool IsPortInUse(int port)
        {
            try
            {
                var process = Process.GetProcessesByName("python");
                return process.Length > 0;
            }
            catch
            {
                return false;
            }
        }

        private void KillExistingServers()
        {
            try
            {
                var currentPid = Environment.ProcessId;
                var processes = Process.GetProcessesByName("python");

                foreach (var process in processes)
                {
                    if (process.Id == currentPid) continue;

                    try
                    {
                        _logger.LogInformation("Killing existing Python process PID {Pid}", process.Id);
                        process.Kill();
                        process.WaitForExit(2000);
                    }
                    catch
                    {
                    }
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to kill existing Python processes");
            }
        }

        private static string FindPythonExecutable()
        {
            var pythonCandidates = new[] { "python", "python3", "py" };

            foreach (var python in pythonCandidates)
            {
                try
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = python,
                        Arguments = "--version",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    };

                    using var process = Process.Start(psi);
                    process?.WaitForExit(2000);

                    if (process?.ExitCode == 0)
                        return python;
                }
                catch
                {
                    continue;
                }
            }

            var pathEnv = Environment.GetEnvironmentVariable("PATH");
            if (!string.IsNullOrEmpty(pathEnv))
            {
                foreach (var path in pathEnv.Split(Path.PathSeparator))
                {
                    foreach (var python in pythonCandidates)
                    {
                        var pythonPath = Path.Combine(path, python + ".exe");
                        if (File.Exists(pythonPath))
                            return pythonPath;

                        pythonPath = Path.Combine(path, python);
                        if (File.Exists(pythonPath))
                            return pythonPath;
                    }
                }
            }

            return "python";
        }

        public async Task<Result<Prediction>> Predict(double sepalLength, double sepalWidth, double petalLength, double petalWidth)
        {
            await _semaphore.WaitAsync();
            try
            {
                if (_pythonProcess == null || _pythonProcess.HasExited)
                {
                    _logger.LogWarning("Python server was not running, restarting...");
                    StartPythonServer();
                    await Task.Delay(1000);
                }

                var request = new
                {
                    features = new[] { sepalLength, sepalWidth, petalLength, petalWidth }
                };

                var jsonRequest = JsonSerializer.Serialize(request);
                _logger.LogDebug("Sending prediction request: {Request}", jsonRequest);

                var response = await SendWebSocketRequestAsync(jsonRequest);
                _logger.LogDebug("Received response: {Response}", response);

                var apiResponse = JsonSerializer.Deserialize<ApiResponse>(response);
                if (apiResponse == null || !apiResponse.Success || apiResponse.Data == null)
                {
                    var errorMsg = apiResponse?.Error ?? "Unknown error";
                    _logger.LogWarning("Prediction failed: {Error}", errorMsg);
                    return Result<Prediction>.CreateError(
                        errorMsg,
                        exceptions: apiResponse == null ? new[] { new Exception("Failed to parse response") } : null);
                }

                var prediction = new Prediction
                {
                    Probabilities = apiResponse.Data.Probabilities,
                    PredictedClass = apiResponse.Data.PredictedClass,
                    PredictedSpecies = apiResponse.Data.PredictedSpecies
                };

                _logger.LogInformation("Prediction completed: {Species} (class {Class})",
                    prediction.PredictedSpecies, prediction.PredictedClass);

                return Result<Prediction>.CreateSuccess(prediction, "Prediction completed successfully");
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Prediction failed for features: {SepalL}, {SepalW}, {PetalL}, {PetalW}",
                    sepalLength, sepalWidth, petalLength, petalWidth);
                return Result<Prediction>.CreateError("Prediction failed", exceptions: new[] { ex });
            }
            finally
            {
                _semaphore.Release();
            }
        }

        private async Task<string> SendWebSocketRequestAsync(string requestJson)
        {
            _webSocket = new ClientWebSocket();
            await _webSocket.ConnectAsync(new Uri(WebSocketUrl), CancellationToken.None);
            _logger.LogDebug("Connected to WebSocket at {Url}", WebSocketUrl);

            var requestBytes = System.Text.Encoding.UTF8.GetBytes(requestJson);
            await _webSocket.SendAsync(new ArraySegment<byte>(requestBytes), WebSocketMessageType.Text, true, CancellationToken.None);

            var buffer = new byte[4096];
            var result = await _webSocket.ReceiveAsync(new ArraySegment<byte>(buffer), CancellationToken.None);
            var response = System.Text.Encoding.UTF8.GetString(buffer, 0, result.Count);

            await _webSocket.CloseAsync(WebSocketCloseStatus.NormalClosure, string.Empty, CancellationToken.None);

            return response;
        }

        public void Dispose()
        {
            if (_disposed)
                return;

            _disposed = true;
            _webSocket?.Dispose();
            _webSocket = null;

            if (_pythonProcess != null && !_pythonProcess.HasExited)
            {
                _logger.LogInformation("Stopping Python IrisAI server (PID {Pid})...", _pythonProcess.Id);
                _pythonProcess.Kill();
                _pythonProcess.WaitForExit();
                _pythonProcess.Dispose();
                _pythonProcess = null;
            }

            _semaphore.Dispose();
        }
    }

    public readonly struct Result<T>
    {
        public T? Value { get; }
        public bool Success { get; }
        public string Message { get; }
        public string[]? Errors { get; }
        public Exception[]? Exceptions { get; }

        private Result(T? value, bool success, string message, string[]? errors, Exception[]? exceptions)
        {
            Value = value;
            Success = success;
            Message = message;
            Errors = errors;
            Exceptions = exceptions;
        }

        public static Result<T> CreateSuccess(T value, string message = "Success")
            => new(value, true, message, null, null);

        public static Result<T> CreateError(string message, string[]? errors = null, Exception[]? exceptions = null)
            => new(default, false, message, errors, exceptions);

        public object ToApiResult() => new { Success = Success, Message = Message, Errors = Errors, Value = Value };
    }
}

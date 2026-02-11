using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;
using System.ComponentModel.DataAnnotations;
using System.Diagnostics;
using System.Net.WebSockets;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Hosting;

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
        private readonly string _modelPath;
        private readonly string _pythonScriptPath;
        private readonly string _basePath;
        private const string WebSocketUrl = "ws://localhost:8765";

        private readonly ILogger<IrisAIService> _logger;
        private Process? _pythonProcess;
        private ClientWebSocket? _webSocket;
        private readonly SemaphoreSlim _semaphore = new(1, 1);
        private bool _disposed;

        public IrisAIService(ILogger<IrisAIService> logger, IWebHostEnvironment env)
        {
            _logger = logger;
            _basePath = Path.Combine(env.ContentRootPath, "model");
            _pythonScriptPath = Path.Combine(_basePath, "main.py");
            _modelPath = Path.Combine(_basePath, "model_weights.csv");
            StartPythonServer();
            Task.Delay(2000).Wait();
        }

        private void StartPythonServer()
        {
            try
            {
                _logger.LogInformation("Starting Python IrisAI server...");

                var startInfo = new ProcessStartInfo
                {
                    FileName = "python",
                    Arguments = $"\"{_pythonScriptPath}\" server --host localhost --port 8765 --model \"{_modelPath}\"",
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
                        _logger.LogDebug("[Python] {Message}", args.Data);
                };

                _pythonProcess.ErrorDataReceived += (sender, args) =>
                {
                    if (!string.IsNullOrEmpty(args.Data))
                        _logger.LogDebug("[Python] {Message}", args.Data);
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

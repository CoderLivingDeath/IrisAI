
namespace IrisAI.Controllers
{
    public interface IResult<T>
    {
        string[]? Errors { get; }
        Exception[]? Exceptions { get; }
        string Message { get; }
        bool Success { get; }
        T? Value { get; }
    }
}
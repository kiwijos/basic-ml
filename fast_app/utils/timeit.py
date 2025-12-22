import time
from typing import Callable, Any, Tuple

def time_execution(func: Callable[..., Any], *args, **kwargs) -> Tuple[float, Any]:
    """
    Execute a function and return the execution time in seconds and the result.
    
    Args:
        func: The function to execute
        *args: Positional arguments for the function
        **kwargs: Keyword arguments for the function
        
    Returns:
        Tuple containing (execution_time_seconds, function_result)
    """
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    execution_time = end_time - start_time
    return execution_time, result

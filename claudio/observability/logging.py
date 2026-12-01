import logging

# root logger at WARNING - suppresses noisy third-party logs (openai, httpcore, etc)
logging.basicConfig(
   level=logging.WARNING,
   format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

def get_logger(logger_name: str) -> logging.Logger:
   # our own loggers run at DEBUG - only third-party ones are suppressed
   logger = logging.getLogger(logger_name)
   logger.setLevel(logging.DEBUG)
   return logger
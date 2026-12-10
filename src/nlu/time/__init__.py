"""Time phrases to a date and time: `parse(text, now)` (spec time-parser).

A small tagger (BERTimbau, `time.int8.onnx`) labels the role of each word of the phrase: a number of a duration, a clock hour, a weekday, a day
part, and so on. Plain code (`resolve`) reads the values from the words and builds the date from `now` and the time zone. The model never writes
a date. The files are in the model folder, next to the ones of the joint model; a missing file raises `ModelUnavailable` (the chat stays pending).
"""

from nlu.time.pipeline import default_runtime, parse
from nlu.time.resolve import Parsed, resolve
from nlu.time.runtime import TimeRuntime

__all__ = ["Parsed", "TimeRuntime", "default_runtime", "parse", "resolve"]

# /explain failure behaviour (model: qwen2.5-7b-instruct-base)

| Case | Pass | report_status | Model results kept | Seconds | Reason | Agent errors |
|---|---|---|---|---|---|---|
| Ollama stopped | pass | unavailable | 5 | 13.5 | report unavailable: the LLM did not return a valid answer (ConnectError) | report_unavailable: ConnectError: [Errno -2] Name or service not known |
| LLM timeout (5 s) | pass | unavailable | 5 | 13 | report unavailable: the LLM did not return a valid answer (ReadTimeout) | report_unavailable: ReadTimeout: timed out |

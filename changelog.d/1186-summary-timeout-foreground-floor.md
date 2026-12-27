- Fix: the foreground compression sweep now follows Hermes's 300 s compression timeout floor
  when no foreground hard bound is configured, and the summary timeout default is floored the
  same way even when `auxiliary.compression.timeout` is unset, so a slow summary call on a large
  hidden leaf is no longer cut at 120 s and recorded as no progress.

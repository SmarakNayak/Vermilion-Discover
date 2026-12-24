# Runs a model over a batch without letting one bad file stop a pass.
def run_batch(work, rows, items):
    """work(items) returns one result per item, and rows[i] is the row items[i] came from. Returns
    (done, failed): done is [(row, result)], failed is [(row, error)]. If the batch raises, its items
    run one at a time to find the bad ones. If every one of several items fails, the fault isn't in
    the files, so it raises instead of letting the pass skip past them all."""
    if not rows:
        return [], []
    try:
        return list(zip(rows, work(items))), []
    except Exception as batch_error:
        if len(rows) == 1:
            return [], [(rows[0], batch_error)]
        done, failed = [], []
        for row, item in zip(rows, items):
            try:
                done.append((row, work([item])[0]))
            except Exception as e:
                failed.append((row, e))
        if not done:
            raise
        return done, failed

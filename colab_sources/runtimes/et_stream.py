from stream import O,streams,time
if __name__=='__main__':
    while not all((O/f).exists() for f in ['et_complete.json','scoring_complete.json','et_timing_complete.json']):time.sleep(15)
    streams(et=True)

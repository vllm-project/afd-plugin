from torch_npu.profiler.profiler import analyse
import sys
if __name__=='__main__':
    analyse(sys.argv[1],max_process_number=4)

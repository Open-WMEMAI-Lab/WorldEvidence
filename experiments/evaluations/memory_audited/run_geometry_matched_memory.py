"""Evaluate the established bounded-wrist geometry correction on fresh recurrence cases. Analyze the original and corrected cost arms separately."""
import run_recurrence as r
from run_topology import bounded
if __name__=='__main__':
 r.controller=bounded
 r.main()

"""Regenerate the five original training pairs, expose post-loss readouts."""
import numpy as np
import budget_study as study

def main():
    weights={}
    for f in range(5):
        for mode in ['graph','time']:
            net=study.train_pair(f, temporal=(mode=='time'))[1]
            for j,w in enumerate(net.parameters()):
                weights[f'{mode}{f}_{j}']=w.detach().numpy()
        print('regenerated post-loss models',f,flush=True)
    np.savez(study.OUT/'transfer_fits.npz',**weights)

if __name__=='__main__':
    main()

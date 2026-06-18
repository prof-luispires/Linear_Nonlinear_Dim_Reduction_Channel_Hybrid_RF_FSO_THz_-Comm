#!/usr/bin/env python3
"""
04_statistical_significance.py

Major Revision


Statistical significance


"""


import numpy as np
import pandas as pd


from scipy.stats import ttest_rel
from scipy.stats import wilcoxon


from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import cross_validate


from mr_common import *




############################################################################

DATASET="diverse_dataset_all_scenarios_5000.csv"

OUTDIR="results_significance"

ensure_dir(OUTDIR)

############################################################################


df=load_dataset(DATASET)


X,y=prepare_X_y(df)


cv=RepeatedStratifiedKFold(

            n_splits=5,
            n_repeats=5,
            random_state=42
)



models={


'RF':get_base_models(True)['RandomForest'],


'XGB':get_base_models(True)['XGBoost'],


'GB':get_base_models(True)['GradientBoosting']

}



comparisons=[


('RF','original','pca'),

('RF','original','kpca'),



('XGB','original','pca'),

('XGB','original','kpca'),



('GB','original','pca')

]



results=[]



for model,rep1,rep2 in comparisons:



    clf=models[model]



    p1=make_pipeline(


                clf,


                representation=rep1

                )



    p2=make_pipeline(


                clf,


                representation=rep2

                )



    s1=cross_validate(

                p1,

                X,

                y,

                cv=cv,

                scoring='accuracy',

                n_jobs=1

                )



    s2=cross_validate(

                p2,

                X,

                y,

                cv=cv,

                scoring='accuracy',

                n_jobs=1

                )




    a=s1['test_score']

    b=s2['test_score']



    tt=ttest_rel(a,b)



    ww=wilcoxon(a,b)



    d=np.mean(a-b)/np.std(a-b)



    results.append({



        'Model':model,


        'Comp':f'{rep1} vs {rep2}',



        'Acc1':a.mean(),

        'Acc2':b.mean(),




        't_pvalue':tt.pvalue,



        'wilcoxon_p':ww.pvalue,



        'cohens_d':d


    })





res=pd.DataFrame(results)




res.to_csv(

        OUTDIR+"/significance.csv",

        index=False

)



print()

print(res)



print()

print("DONE")

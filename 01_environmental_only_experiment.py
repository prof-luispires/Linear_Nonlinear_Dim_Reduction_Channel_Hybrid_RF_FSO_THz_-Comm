#!/usr/bin/env python3
"""
Environmental only experiment


REV3


Only environmental variables


distance

humidity

visibility

rain

Cn2



No SNR


No Capacity


No Eb


No pathloss


"""



from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import cross_validate


from mr_common import *



##############################################################################

DATASET="diverse_dataset_all_scenarios_5000.csv"


OUTDIR="results_environmental_only"


##############################################################################


ensure_dir(OUTDIR)



df=load_dataset(DATASET)



X,y=prepare_X_y(

            df,

            feature_mode="environmental_only"

)



print()

print("Features")


print(X.columns)

print()



cv=RepeatedStratifiedKFold(

            n_splits=5,

            n_repeats=1,

            random_state=42

)



models=get_base_models(

            include_xgb=True

)



scoring={


'accuracy':'accuracy',

'f1_macro':'f1_macro',

'balanced_accuracy':'balanced_accuracy'

}



rows=[]



for name,clf in models.items():


    print()

    print("Running")

    print(name)


    pipe=make_pipeline(

                    clf,

                    representation="original"

                    )


    scores=cross_validate(


                pipe,


                X,

                y,


                cv=cv,


                scoring=scoring,


                n_jobs=-1

                )



    rows.append({


        'Model':name,


        'Accuracy':

        scores['test_accuracy'].mean(),


        'Accuracy_std':

        scores['test_accuracy'].std(),



        'F1':


        scores['test_f1_macro'].mean(),



        'Balanced':


        scores['test_balanced_accuracy'].mean()


    })



results=pd.DataFrame(rows)



results=results.sort_values(

                by='Accuracy',

                ascending=False

)



results.to_csv(

        OUTDIR+"/environmental_results.csv",

        index=False

)


print()



print(results)



print()

print("DONE")



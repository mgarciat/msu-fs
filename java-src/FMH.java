/*
 *    This program is free software; you can redistribute it and/or modify
 *    it under the terms of the GNU General Public License as published by
 *    the Free Software Foundation; either version 2 of the License, or
 *    (at your option) any later version.
 *
 *    This program is distributed in the hope that it will be useful,
 *    but WITHOUT ANY WARRANTY; without even the implied warranty of
 *    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *    GNU General Public License for more details.
 *
 *    You should have received a copy of the GNU General Public License
 *    along with this program; if not, write to the Free Software
 *    Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA.
 */
/**
 * CMIM.java Copyright (C) 2008-2012 Miguel Garcia Torres
 */
package upo.jml.prediction.classification.fss.algorithms;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import upo.jcu.io.JnsIoUtils;
import upo.jcu.math.MathUtils;
import upo.jcu.math.MatrixUtils;
import upo.jcu.math.SubsetnCrCombinationsIterator;
import upo.jcu.math.data.dataset.DataType;
import upo.jcu.math.stat.MultivariateStatUtils;
import upo.jcu.math.stat.StatUtils;
import upo.jcu.str.Utf8Symbols;
import upo.jcu.utils.ArrayUtils;
import upo.jcu.utils.DataConversion;
import upo.jml.data.dataset.ClassificationDataset;
import upo.jml.data.dataset.DatasetUtils;
import upo.jml.data.dataset.OnDiscreteData;
import upo.jml.prediction.classification.analysis.ClassificationMeasures;
import upo.jml.prediction.classification.classifiers.BayesClassifier;
import upo.jml.prediction.classification.core.ClassificationResult;
import upo.jml.prediction.classification.fss.core.FSObjectiveFunction;
import upo.jml.prediction.classification.fss.core.FSResult;
import upo.jml.prediction.classification.fss.core.FSSearchAlgorithm;
import upo.jml.prediction.classification.fss.core.FSSolution;
import upo.jml.prediction.classification.fss.core.SOFFSSearchAlgorithm;
import upo.jml.prediction.classification.fss.evaluation.CrossValidationEvaluation;
import upo.jml.prediction.classification.fss.exps.FSClassificationEvaluationResults;
import upo.jml.prediction.classification.models.BayesModel;

/**
 * Fast Multivariate Symmetrical Uncertainty based  Filter (FMSUF)
 *
 * @author Miguel Garcia Torres (mgarciat[at]upo[dot]es)
 */
public class FMH implements SOFFSSearchAlgorithm, OnDiscreteData {

    private int[][] tdata = null;
    private int[][] dvalues = null;
    private int[] labels = null;
    private int[] lvalues = null;
    private double threshold = 0.;
    private boolean applyNlogNThreshold = false;
    private String[] header = null;
    //private RULE rule = null;
    //private boolean debug = false;

    

    @Override
    public void setObjectiveFunction(FSObjectiveFunction of) throws Exception {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public FSObjectiveFunction getObjectiveFunction() throws Exception {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public FMH clone() {
        FMH search = new FMH();
        search.setThreshold(this.threshold);
        if (this.applyNlogNThreshold) {
            search.setLogThreshold();
        } else {
            search.setThreshold(threshold);
        }

        if (this.tdata != null) {
            search.tdata = ArrayUtils.clone(this.tdata);
        }

        if (this.dvalues != null) {
            search.dvalues = ArrayUtils.clone(this.dvalues);
        }

        if (this.labels != null) {
            search.labels = this.labels.clone();
        }

        if (this.lvalues != null) {
            search.lvalues = this.lvalues.clone();
        }
        return search;
    }

    /**
     * Constructor.
     *
     * @param data
     * @param labels
     */
    public FMH(int[][] data, int[] labels) {
        this(data, labels, 0.);
    }

    public FMH(ClassificationDataset dataset) {
        this(dataset, 0.);
    }

    /**
     * Constructor.
     *
     * @param data
     * @param labels
     * @param thres
     */
    public FMH(int[][] data, int[] labels, double thres) {
        this.setData(data);
        this.setLabels(labels);
        this.setThreshold(thres);
    }

    public FMH(ClassificationDataset dataset, double thres) {
        this.setDataset(dataset);
        this.setThreshold(thres);
    }

    public FMH() {
    }

    public void setData(int[][] data) {
        this.tdata = MatrixUtils.transpose(data);
        this.dvalues = new int[this.tdata.length][];
        for (int i = 0; i < this.tdata.length; i++) {
            this.dvalues[i] = StatUtils.differentValues(this.tdata[i]);
        }
    }

    public void setHeadet(String[] h) {
        this.header = h;
    }

    @Override
    public void setDataset(ClassificationDataset dataset) {
        this.tdata = MatrixUtils.transpose(dataset.getCategoricalData());
        this.labels = dataset.getLabels();
        //
        this.dvalues = new int[this.tdata.length][];
        for (int i = 0; i < this.tdata.length; i++) {
            this.dvalues[i] = dataset.getCategoricalValuesIndexes(i);//StatUtils.differentValues(this.tdata[i]);
        }
        //
        this.lvalues = dataset.getLabelIndexes();
        this.header = dataset.getCategoricalHeader();
    }

    public void setLabels(int[] labels) {
        this.labels = labels;
        this.lvalues = StatUtils.differentValues(this.labels);
    }

    public double getThreshold() {
        return threshold;
    }

    public void setThreshold(double threshold) {
        this.threshold = threshold;
    }

    public void setLogThreshold() {
        this.applyNlogNThreshold = true;
    }

    public void setLogThreshold(boolean lt) {
        this.applyNlogNThreshold = lt;
    }

    @Override
    public FSSolution search() throws Exception {
        int nfeatures = this.tdata.length;
        FSSolution bestSolution = new FSSolution(this.tdata.length);

        //calculate SUC(att, class_att) value
        double[] msu = new double[nfeatures];
        int[] features = new int[nfeatures];
        int[] ndvalues = new int[nfeatures];

        for (int i = 0; i < nfeatures; i++) {
            ndvalues[i] = this.dvalues[i].length;
            msu[i] = StatUtils.symmetricalUncertainty(this.tdata[i], this.dvalues[i].length, this.labels, this.lvalues.length);
            features[i] = i;
        }
        int[] sortedFeatures = ArrayUtils.sortDescending(msu);

        if (this.applyNlogNThreshold) {
            double x = this.tdata.length;
            int inlogn = nfeatures - (int) (x / MathUtils.log2(x)) - 1;
            this.threshold = msu[inlogn];
        }

        int imin = 0;
        int imax = nfeatures - 1;
        //find the lowest index
        //-----
        //System.out.println("imin: " + imin + ", imax: " + imax + " <<" + msu.length);
        //-----
        
        while (imin >= 0 && imax >= 0 && msu[sortedFeatures[imax]] <= this.threshold) {
            imax--;
            //-----
//            System.out.println("imin: " + imin + ", imax: " + imax + " <<" + sortedFeatures[imax] + "<<" + msu[sortedFeatures[imax]] + " <<" + this.threshold);
            //-----
        }
        
        if (imax < 0) {
            imax = 0;
        }
        /*if (debug) {
            System.out.println("SU(i,c): " + ArrayUtils.toString(msu, sortedFeatures,4));
            System.out.println("features: " + ArrayUtils.toString(features, sortedFeatures));
            System.out.println("features hedaer: " + ArrayUtils.toString(sortedFeatures, this.header));
            System.out.println("[imin,imax] = [" + imin + "," + imax + "]");
            for (int i = imin; i < nfeatures; i++) {
                System.out.println("\tfeature: " + features[sortedFeatures[i]] + " (" + this.header[features[sortedFeatures[i]]] + ")\tSU_ic: " + msu[sortedFeatures[i]]);
            }
        }*/

        /////////////////////////////
        //remove redundant features//
        /////////////////////////////
        // SU(Xj,C) >= SU(Xi,C)  && SU(Xi,Xj) >= SU(Xi,C) >>>>> MSU(S Xj C) >= MSU(S Xi C) && MSU(S,Xi,Xj) >= MSU(S,Xi,C)
        //first iteration S = empty
        boolean[] removed = new boolean[imax + 1];
        Arrays.fill(removed, false);

        bestSolution.add(sortedFeatures[imin]);
        removed[imin] = true;

        /*if (debug) {
            System.out.println("best solution: " + bestSolution);
            System.out.println("\tfeature j: " + sortedFeatures[imin] + " (" + this.header[sortedFeatures[imin]] + ")");
        }*/

        int rem = imax - 1;
        int Xi = sortedFeatures[imin];
        //imin++;
        for (int j = imin + 1; j <= imax; j++) {
            int Xj = sortedFeatures[j];

            double su_ij = StatUtils.symmetricalUncertainty(this.tdata[Xi], this.dvalues[Xi].length, this.tdata[Xj], this.dvalues[Xj].length);
            double su_jc = msu[sortedFeatures[j]];
            
            if (su_ij >= su_jc) {
                removed[j] = true;
                rem--;
                /*if (debug) {
                    System.out.print("\t\t<" + j + ">[*]");
                }*/
            } /*else {
                if (debug) {
                    System.out.print("\t\t<" + j + ">");
                }
            }*/
            /*if (debug) {
                System.out.println("feature j: " + Xj + "(" + this.header[Xj] + ")" + ", SU(" + Xj + ",C)=" + su_jc + ", SU(" + Xi + "," + Xj + ")=" + su_ij);
            }*/
        }
        /*if (debug) {
            System.out.println("imin: " + imin);
        }*/
        //System.exit(-1);
        int i = imin;
        int iteration = 0;

        while (i < imax && rem >= 0) {
            int[] S = bestSolution.features();
            //System.out.println("\tB i: " + i + ", " + sortedFeatures[i]);
            i = this.nextFalse(removed, i + 1);
            //System.out.println("\tA i: " + i + ", " + sortedFeatures[i]);
            bestSolution.add(sortedFeatures[i]);
            removed[i] = true;
            rem--;
            /*if (debug) {
                System.out.println("\tIteration #" + ++iteration + "\tXi=" + sortedFeatures[i] + " -" + this.header[sortedFeatures[i]] + "-\t[" + i + "," + imax + "]");
                System.out.println("\t\tS=" + Arrays.toString(S));
                
                System.out.println("\t\tbest solution: " + bestSolution);
                System.out.println("\t\tbest solution features label: " + ArrayUtils.toString(bestSolution.features(), this.header));
            }*/
            //double msu_sc = MultivariateStatUtils.symmetricalUncertainty(this.tdata, ndvalues, S, this.labels, this.lvalues.length);
            //double msu_sic = MultivariateStatUtils.symmetricalUncertainty(this.tdata, ndvalues, bestSolution.features(), this.labels, this.lvalues.length);
            //MSU(S Xj C) >= MSU(S Xi C) && MSU(S,Xi,Xj) >= MSU(S,Xi,C)
            // SU(Xj,C) >= SU(Xi,C)  && SU(Xi,Xj) >= SU(Xi,C) >>>>> L1: !(MSU(S Xi Xj C) >= MSU(S Xi C) && MSU(S,Xi,Xj) < MSU(S,Xi,C))
            //                                                      L2: MSU(S,Xi,C) >= MSU(S,X_j,C) && MSU(S,Xi,Xj) >= MSU(S,Xi,C)
            for (int j = i + 1; j <= imax; j++) {
                if (!removed[j]) {
                    FSSolution sol = new FSSolution(S, bestSolution.maxSize());
                    sol.add(sortedFeatures[j]);
                    //double msu_sjc = MultivariateStatUtils.symmetricalUncertainty(this.tdata, ndvalues, sol.features(), this.labels, this.lvalues.length);
                    sol.add(sortedFeatures[i]);
                    double msu_sij = MultivariateStatUtils.symmetricalUncertainty(this.tdata, ndvalues, sol.features());
                    double su_ij = StatUtils.symmetricalUncertainty(this.tdata[sortedFeatures[i]], ndvalues[sortedFeatures[i]], this.tdata[sortedFeatures[j]], ndvalues[sortedFeatures[j]]);
                    double su_jc = StatUtils.symmetricalUncertainty(this.tdata[sortedFeatures[j]], ndvalues[sortedFeatures[j]], this.labels, this.lvalues.length);
                    //double su_ic = StatUtils.symmetricalUncertainty(this.tdata[sortedFeatures[i]], ndvalues[sortedFeatures[i]], this.labels, this.lvalues.length);
                    
                    //double msu_sijc = MultivariateStatUtils.symmetricalUncertainty(this.tdata, ndvalues, sol.features(), this.labels, this.lvalues.length);
                    
                    /*if (debug) {
                        System.out.print("\t\t");
                    }*/
                    double mx_red = (msu_sij > su_ij) ? msu_sij : su_ij;
                    //double mn_red = (msu_sij <= su_ij) ? msu_sij : su_ij;
                    //double mx_rel = (msu_sijc > su_jc) ? msu_sijc : su_jc;
                    //double mn_rel = (msu_sijc < su_jc) ? msu_sijc : su_jc;
//                    if ((mx_red >= su_jc) || (msu_sic >= msu_sijc) ) {
                    if (mx_red >= su_jc) {
                    //if ((mx_red >= su_jc) && (msu_sijc <= msu_sic)) {
                    //if (mx_red >= mx_rel) {
                        removed[j] = true;
                        rem--;
                        /*if (debug) {
                            System.out.print("[*]");
                        }*/
                    }
                    /*if (debug) {
                        System.out.println("\t (" + j + ")\t[" + sortedFeatures[j]
                                + "]\t-" + this.header[sortedFeatures[j]]
                                + "-\t\tMSU(S,Xi,Xj)=" + DataConversion.numberToString(msu_sij, 4)
                                + ", MSU(S,Xi,C)=" + DataConversion.numberToString(msu_sic, 4)
                                + ", MSU(S,Xj,C)=" + DataConversion.numberToString(msu_sjc, 4)
                                + ", MSU(S,C)=" + DataConversion.numberToString(msu_sc, 4)
                                + ", MSU(S,Xi,Xj,C)=" + DataConversion.numberToString(msu_sijc, 4)
                                + ", SU(Xj,C)=" + DataConversion.numberToString(su_jc, 4)
                                + ", SU(Xi,Xj)=" + DataConversion.numberToString(su_ij, 4));
                    }*/
                }
            }
            /*if (debug) {
                System.out.println("\t\t\t" + Arrays.toString(removed));
            }*/
        }
        return bestSolution;
    }

    protected int nextFalse(boolean[] arr, int currentIdx) {
        int idx = currentIdx;
        boolean stop = false;
        while (idx < arr.length && !stop) {
            stop = (!arr[idx]) ? true : false;
            if (!stop) {
                idx++;
            }
        }
        return idx;
    }

    public static void main(String[] args) throws Exception {
        boolean expsOnRealData = true;
//        testMCFS();
//        System.exit(-1);
        
        if (expsOnRealData) {
            String[] dsets = new String[]{
                //"kddcup/KDDCup99", "nips2003/arcene", "nips2003/madelon", "nips2003/dexter",
                "melanoma_py",
                "colon_tumor", "vns/ma_breast_cancer_gravier",
                "vns/central_nervous_system", "vns/lymphoma_cancer_shipp",
                "vns/lung_cancer", "vns/prostate_cancer_singh",
                "vns/breast_cancer_chin", "vns/breast_colon_chowdary",
                "vns/crohn_burczynski", "vns/alt",
                "vns/structure", "vns/disease",
                "vns/function", "vns/ship", //12,13
                "vns/grain", "mvsu/MLL", "coil2000",
                "ionosphere", "spambase", "optdigits"}; //17
            int idx = 1;
            System.out.println("MFCBF: " + testMSUFS_cv(dsets[idx]));
            //System.out.println("MFCBF: " + testMFCBFCt_cdo_cv("cabimer/D00-MEF-TOP2B_GCRND-s8000", RULE.RULE_MSU));
            //System.out.println("FCBFCt: " + testFCBFCt_cv(dsets[idx]));
            System.out.println("FCBF: " + testFCBF_cv(dsets[idx]));
            //System.out.println("FCBF_{CFS}: " + testFCBFCFS_cv(dsets[idx]));
        } else {
            System.out.println(">>>");
            String[] sdset = new String[]{"msu/dataset_5_variables", "msu/dataset_10_variables","corral", "corral46", "corral47", "led7", "led24", "D1k.all", "D5k.all"};
            int si = 1;
            testMSUFS_SyntheticData(sdset[si]);
            testFCBFOnSyntheticData(sdset[si]);
            System.out.println("<<<");
//            testFCBFCFSOnSyntheticData(sdset[si]);
        }
    }
    
    //====================================================================//
    //====================================================================//
    //====================================================================//
    //====================================================================//
    //====================================================================//
    public static String testFSSearchAlgorithm_cv(String dset, FSSearchAlgorithm algorithm) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(1234579);
        cv.setFSSearchAlgorithm(algorithm);
        String txt = dset + "\t" + algorithm.getClass().getSimpleName();
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults);
        }
        return txt;
    }

    public static void testFSSearchAlgorithmOnSyntheticData(String dset, FSSearchAlgorithm algorithm) throws Exception {
        int classIndex = -1;
        //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere", };
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        if (dataset.getDataType().equals(DataType.NUMERICAL)) {
            dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
        } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
            throw new Exception("MIXED dataset not allowed!");
        }
        //System.out.println(dataset);
        int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
        int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
        //MFCBFCtSearch algorithm = new MFCBFCtSearch(data, labels);
        //algorithm.
        //algorithm.setHeadet(dataset.getCategoricalHeader());
        FSSolution solution = algorithm.search();
        System.out.print("MFCBF-Ct solution: " + solution + ", >>>");

        int[] feats = solution.features();
        String[] header = dataset.getCategoricalHeader();
        for (int i = 0; i < feats.length - 1; i++) {
            System.out.print(header[feats[i]] + ",");
        }
        System.out.println(header[feats[feats.length - 1]]);
        BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
        BayesModel model = bayes.getModel();
        double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
        ClassificationResult cresult = new ClassificationResult(labels, pred);
        System.out.println("\tacc:" + cresult.accuracy());
    }

    public static void testMSUFS_SyntheticData(String dset) throws Exception {
        int classIndex = -1;
        //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere", };
        String path = "/dat/inv/ldi/dm/cdd/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        if (dataset.getDataType().equals(DataType.NUMERICAL)) {
            dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
        } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
            throw new Exception("MIXED dataset not allowed!");
        }
        //System.out.println(dataset);
        int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
        int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
        FMH algorithm = new FMH(data, labels);
//        algorithm.setRule(rule);
        algorithm.setHeadet(dataset.getCategoricalHeader());
        FSSolution solution = algorithm.search();
        System.out.print("MSUFSSearch solution: " + solution + ", >>>");

        int[] feats = solution.features();
        String[] header = dataset.getCategoricalHeader();
        for (int i = 0; i < feats.length - 1; i++) {
            System.out.print(header[feats[i]] + ",");
        }
        System.out.println(header[feats[feats.length - 1]]);
//        BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
//        BayesModel model = bayes.getModel();
//        double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
//        ClassificationResult cresult = new ClassificationResult(labels, pred);
//        System.out.println("\tacc:" + cresult.accuracy());
    }

    public static void testFCBFOnSyntheticData(String dset) throws Exception {
        int classIndex = -1;
        //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere", };
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        if (dataset.getDataType().equals(DataType.NUMERICAL)) {
            dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
        } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
            throw new Exception("MIXED dataset not allowed!");
        }
        //System.out.println(dataset);
        int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
        int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
        FCBFSearch algorithm = new FCBFSearch(data, labels);
        FSSolution solution = algorithm.search();
        System.out.println("FCBF solution: " + solution);
        int[] feats = solution.features();
        dataset = dataset.getFeatureFilteredDataset(feats);
        System.out.println(dataset);

//        BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
//        BayesModel model = bayes.getModel();
//        double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
//        ClassificationResult cresult = new ClassificationResult(labels, pred);
//        System.out.println("\tacc:" + cresult.accuracy());
    }

    public static void testFCBFCFSOnSyntheticData(String dset) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        if (dataset.getDataType().equals(DataType.NUMERICAL)) {
            dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
        } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
            throw new Exception("MIXED dataset not allowed!");
        }
        //System.out.println(dataset);
        int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
        int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
        FCBFCFSSearch algorithm = new FCBFCFSSearch(data, labels);
        FSSolution solution = algorithm.search();
        System.out.println("FCBF-CFS solution: " + solution);
        int[] feats = solution.features();
        dataset = dataset.getFeatureFilteredDataset(feats);
        System.out.println(dataset);
//        BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
//        BayesModel model = bayes.getModel();
//        double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
//        ClassificationResult cresult = new ClassificationResult(labels, pred);
//        System.out.println("\tacc:" + cresult.accuracy());
    }

    public static String testMSUFS_cv(String dset) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();

        //LibSVMClassifier svm = new 
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(1234579);
        MH search = new MH();
//        search.setRule(rule);
        cv.setFSSearchAlgorithm(search);
        String txt = "";
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            double stdevFeats = ClassificationMeasures.nfeaturesStdev(fsResults);
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevFeats, 2);
            for (int i = 0; i < fsResults.size(); i++) {
                FSResult result = fsResults.get(i);
                txt += "\n\tAttributes: " + Arrays.toString(result.getFeatures());
            }
        }
        return txt;
    }

    public static String testMFCBFCt_cdo_cv(String dset) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/cdd/" + dset + ".cdo";
        ClassificationDataset dataset = JnsIoUtils.load(new File(path));

        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();

        //LibSVMClassifier svm = new 
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(1234579);
        FMH search = new FMH();
//        search.setRule(rule);
        cv.setFSSearchAlgorithm(search);
        String txt = "";
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults);
        }
        return txt;
    }

    public static String testFCBFCt_cv(String dset) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/cdd/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(1234579);
        cv.setFSSearchAlgorithm(new FCBFCtSearch());
        String txt = "";
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "FCBF Ct acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults);
        }
        return txt;
    }

    public static String testFCBF_cv(String dset) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(1234579);
        cv.setFSSearchAlgorithm(new FCBFSearch());
        String txt = "";
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            double stdevFeats = ClassificationMeasures.nfeaturesStdev(fsResults);
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevFeats, 2);
            //txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults);
            for (int i = 0; i < fsResults.size(); i++) {
                FSResult result = fsResults.get(i);
                txt += "\n\tAttributes: " + Arrays.toString(result.getFeatures());
            }
        }
        return txt;
    }

    public static String testFCBFCFS_cv(String dset) throws Exception {
        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(1234579);
//        FCBFCFSSearch algorithm = (data, labels);
        cv.setFSSearchAlgorithm(new FCBFCFSSearch());
        String txt = "";
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults);
        }
        return txt;
    }

    public static String testMFVBF_Ct(String dset) throws Exception {
        int classIndex = -1;
        //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere"};
        String path = "/dat/inv/ldi/dm/datasets/" + dset + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);
        /*
         if (dataset.getDataType().equals(DataType.NUMERICAL)) {
         dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
         } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
         throw new Exception("MIXED dataset not allowed!");
         }*/
        int r = 1;
        int k = 5;
        CrossValidationEvaluation cv = new CrossValidationEvaluation();
        cv.setClassifier(new BayesClassifier());
        cv.setDataset(dataset);
        cv.setFSEvaluator(null);
        cv.setR(r);
        cv.setK(k);
        cv.setSeed(11524);
        cv.setFSSearchAlgorithm(new FMH());
        String txt = "";
        if (cv.evaluate()) {
            FSClassificationEvaluationResults results = cv.getResults();
            List<ClassificationResult> cresults = results.getTestResults();
            double accuracy = ClassificationMeasures.accuracy(cresults);
            double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
            txt += "acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2);

            List<FSResult> fsResults = results.getFSResults();
            txt += "\t#features: " + ClassificationMeasures.nfeatures(fsResults);
        }
        return txt;
    }

    /*
     public static void testFCBFCt(String dset) throws Exception {
     int classIndex = -1;
     //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere"};
     String path = "/inv/ldi/md/cdd/" + dset + ".arff";
     ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);
        
     int r = 1;
     int k = 5;
     CrossValidationEvaluation cv = new CrossValidationEvaluation();
     cv.setClassifier(new BayesClassifier());
     cv.setDataset(dataset);
     cv.setFSEvaluator(null);
     cv.setR(r);
     cv.setK(k);
     cv.setSeed(1234579);
     cv.setFSSearchAlgorithm(new FCBFCtSearch());

     if (cv.evaluate()) {
     FSClassificationEvaluationResults results = cv.getResults();
     List<ClassificationResult> cresults = results.getTestResults();
     double accuracy = ClassificationMeasures.accuracy(cresults);
     double stdevAcc = ClassificationMeasures.accuracyStdev(cresults);
     System.out.println("acc: " + DataConversion.toString(accuracy * 100, 2) + " " + Utf8Symbols.PLUS_MINUS + " " + DataConversion.toString(stdevAcc * 100, 2));

     List<FSResult> fsResults = results.getFSResults();
     System.out.println("#features: " + ClassificationMeasures.nfeatures(fsResults));
     }
     }

     public static void testMFCBF(String dset) throws Exception {
     int classIndex = -1;
     //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere"};
     String path = "/inv/ldi/md/cdd/" + dset + ".arff";
     ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

     if (dataset.getDataType().equals(DataType.NUMERICAL)) {
     dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
     } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
     throw new Exception("MIXED dataset not allowed!");
     }
     int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
     int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
     MFCBFCtSearch algorithm = new MFCBFCtSearch(data, labels);
     algorithm.setThreshold(0.001);
     FSSolution solution = algorithm.search();
     System.out.println("MFCBF solution: " + solution);

     BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
     BayesModel model = bayes.getModel();
     double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
     ClassificationResult cresult = new ClassificationResult(labels, pred);
     System.out.println("\tacc:" + cresult.accuracy());
     }

     public static void testFCBF(String dset) throws Exception {
     int classIndex = -1;
     //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere", };
     String path = "/inv/ldi/md/cdd/" + dset + ".arff";
     ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

     if (dataset.getDataType().equals(DataType.NUMERICAL)) {
     dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
     } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
     throw new Exception("MIXED dataset not allowed!");
     }
     //System.out.println(dataset);
     int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
     int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
     FCBFSearch algorithm = new FCBFSearch(data, labels);
     FSSolution solution = algorithm.search();
     System.out.println("FCBF solution: " + solution);

     BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
     BayesModel model = bayes.getModel();
     double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
     ClassificationResult cresult = new ClassificationResult(labels, pred);
     System.out.println("\tacc:" + cresult.accuracy());
     }

     public static void testFCBFCFS(String dset) throws Exception {
     int classIndex = -1;
     //String[] sdatasets = new String[]{"corral", "corral46", "corral47", "ionosphere", };
     String path = "/inv/ldi/md/cdd/" + dset + ".arff";
     ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

     if (dataset.getDataType().equals(DataType.NUMERICAL)) {
     dataset = DatasetUtils.dicretizeNumericalDatasetViaFayyad(dataset);
     } else if (dataset.getDataType().equals(DataType.NUMERICAL_CATEGORICAL)) {
     throw new Exception("MIXED dataset not allowed!");
     }
     //System.out.println(dataset);
     int[][] data = dataset.getCategoricalData();//DatasetUtils.iris_discrete;
     int[] labels = dataset.getLabels(); //DatasetUtils.iris_labels;
     FCBFCFSSearch algorithm = new FCBFCFSSearch(data, labels);
     FSSolution solution = algorithm.search();
     System.out.println("FCBF solution: " + solution);

     BayesClassifier bayes = new BayesClassifier(dataset.getFeatureFilteredDataset(solution.features()));//
     BayesModel model = bayes.getModel();
     double[][] pred = model.distributionOfClassification(dataset.getFeatureFilteredDataset(solution.features()));
     ClassificationResult cresult = new ClassificationResult(labels, pred);
     System.out.println("\tacc:" + cresult.accuracy());
     }
     */
    public static void testMCFS() throws Exception {
        String[] sdset = new String[]{"msu/dataset_5_variables", "msu/dataset_10_variables", "corral", "corral46", "corral47", "led7", "led24", "D1k.all", "D5k.all", "monks-1", "monks-2p", "monks-3p"};
        int idx = 1;

        int classIndex = -1;
        String path = "/dat/inv/ldi/dm/cdd/" + sdset[idx] + ".arff";
        ClassificationDataset dataset = DatasetUtils.loadArffDataset(new File(path), classIndex);

        int n = dataset.numberOfFeatures();

        int[] labels = dataset.getLabels();
        int nlabels = dataset.numberOfLabels();
        
        int[][] tdata = MatrixUtils.transpose(dataset.getCategoricalData());
        int[] cardinalities = dataset.getCategoricalCardinalities();

        double max = Double.NEGATIVE_INFINITY;
        int[] Smax = null;
        for (int r = 1; r <= n; r++) {
            SubsetnCrCombinationsIterator subsets = new SubsetnCrCombinationsIterator(n, r);
            
            while (subsets.hasNext()) {
                int[] S = subsets.next();
                System.out.print("S: " + Arrays.toString(ArrayUtils.getElements(dataset.getCategoricalHeader(), S))); //Arrays.toString(S) + ": " +
                double msu_sc = MultivariateStatUtils.symmetricalUncertainty(tdata, cardinalities, S, labels, nlabels);
                double msu_s = (S.length == 1) ? 1 : MultivariateStatUtils.symmetricalUncertainty(tdata, cardinalities, S);
                
                double mcfs = msu_sc  -  Math.sqrt(msu_s + 0.000001);
                
                if (mcfs > max) {
                    max = mcfs;
                    Smax = S.clone();
                }
                
                System.out.println("\tMCFS(S,C): " + DataConversion.numberToString(mcfs, 4) + ", MSU(S)" + DataConversion.numberToString(msu_s, 4) + ", MSU(S,C): " + DataConversion.numberToString(msu_sc, 4));
                
            }

            System.out.println(">>>MAX: " + Arrays.toString(ArrayUtils.getElements(dataset.getCategoricalHeader(), Smax)) + ": " + DataConversion.numberToString(max, 4));
        }
        
    }
}

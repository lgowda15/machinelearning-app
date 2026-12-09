// Credits page content, in the order of mockups/01-credits.html: model groups,
// then testing groups, then integration.
export interface CreditEntry {
  group: number;
  built: string;
  members: string[];
}

export const CREDITS: CreditEntry[] = [
  { group: 1, built: "Decision trees", members: ["Abbubukar Siddique", "Abhijeet M Biradar", "Abhishek Desai", "Aditya G T", "K Abhishek"] },
  { group: 2, built: "Random forest + XGBoost", members: ["Abhilash Gowda B R", "Ashlesh D", "Dhruva Kumar Singh A", "M S Khushi Parashar", "Tharun D K"] },
  { group: 3, built: "RNN · LSTM · GRU", members: ["Abhishek Somanath Mangalawedhe", "Adithya H Hegde", "Bhavana V", "Bindushree M", "Malavika B"] },
  { group: 4, built: "Artificial neural network", members: ["Asha", "Pavan Yallappa Bhajantri", "Pooja", "Poojitha S", "Rohini Navalkar"] },
  { group: 5, built: "KNN · K-Means · GMM", members: ["Deeksha S D", "Harshita Hegde", "K S Srujan", "Prajwal P Lad", "Reshma S"] },
  { group: 6, built: "Regression", members: ["Aditi B M", "Galam Nikhitha", "P Koushika", "Snehaja Reddy R", "Thrisha P"] },
  { group: 7, built: "CNN", members: ["Akshaya G R", "Chaitra B", "G Krithika", "Madhumitha J", "Yashaswini M N"] },
  { group: 8, built: "Assigned: HMM · Naive Bayes", members: ["Amulya R Prasad", "Banka Venkata Manikanta Naidu", "M Dhamodharan Nehru", "Sanjay V", "Sujal S Patake"] },
  { group: 9, built: "DBSCAN · Hierarchical", members: ["Anmol Krishna Kulkarni", "Harshitha H", "Md Adil Ahmed", "Neha Singh R", "Nikita Mahadev Patil"] },
  { group: 11, built: "LDA · QDA", members: ["G C Gaurav", "K Vijay Kumar", "Lathika R Shetty", "Pavan Rao K", "Pragna S"] },
  { group: 13, built: "SVM", members: ["Hriday Das", "Samarth Satyanarayan Bhinge", "Udit Divyanshu Singh", "Usha", "Yashaswini D"] },
  { group: 15, built: "PCA", members: ["Maddineni Niharika", "Praveen Raj R", "Sanketh M Kariyannanavar", "Swetha H", "Varun Kumar S"] },
  { group: 10, built: "Tested groups 2, 3, 8, 9", members: ["Ashok Reddy S", "Bharanikumar S", "Duraibala D", "Gaanashree Y M", "Naveen Joshua G"] },
  { group: 12, built: "Tested groups 4, 6, 11, 13", members: ["Harshitha B R", "Muthuraj S", "Nandeesh N", "Prajwal S", "Tejas B Rao"] },
  { group: 14, built: "Tested groups 1, 5, 7, 15", members: ["Kaajal P", "Koushik C", "Manu M", "Poorna Shree B S", "Prakalya Ganesh"] },
  { group: 16, built: "Integration · HMM · Naive Bayes", members: ["Ketaki Chakraborty", "Lakshmidevi N G", "Likith S Gowda", "Vinayak Dhongadi"] },
];

/** Glue single-letter initials to the word next to them with no-break spaces,
 * so a name wraps only between words, never as "Lakshmidevi N / G". */
export function keepInitialsTogether(name: string): string {
  return name.replace(/(?<=\b[A-Z]) | (?=[A-Z]\b)/g, "\u00A0");
}
